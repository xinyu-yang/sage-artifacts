import os
import json
import shutil
import tempfile
import random
import numpy as np
import pandas as pd
import math
from dataclasses import dataclass
from cluster import Cluster, ALLOCATORS
import netmodel
from job import Job
from trace import Tracer, TRACER
from utils import (add_file_logger,
                   simLogger,
                   merge_graphs,
                   subset_sum_with_solution)
from topo import (Topology, Rack, Node, reserve_multi_node_allocation,
                  create_crux_topo, create_meta_topo, create_lucid_topo)

PLAN_RETRY_LIMIT = 3
RESCHEDULING_POLICY_VERSION = 5
RESCHEDULE_CBC_TIME_LIMIT = 10


class ContentionGroup:
    def __init__(self, job: Job):
        self.jobId = job.jobId
        self.workloadModel = job.workload.model
        self.workloadNetworkIntensity = job.workload.network_intensity
        self.nodes = job.nodes

    def __str__(self):
        return f"({self.jobId}, {self.workloadModel}, {self.workloadNetworkIntensity}, {self.nodes})"


@dataclass
class RepairScope:
    """One closed local-repair instance from the paper: jobs J and node pool P."""

    arrival: Job
    candidate: tuple
    jobs: tuple
    pool: frozenset
    versions: dict

    def signature(self):
        """Deterministic identity used to suppress unchanged release retries."""
        return (
            tuple(sorted(node.name for node in self.candidate)),
            tuple((job.jobId, self.versions[job.jobId]) for job in self.jobs),
            tuple(sorted(node.name for node in self.pool)),
        )


@dataclass
class RescheduleState:
    """Observation or repair state for one contended arrival."""

    scope: RepairScope | None
    plan: dict | None
    activated: bool = False
    repairStarted: bool = False
    solverExhausted: bool = False
    lastJointComplexity: int | None = None
    observedVersion: int | None = None


class Simulator:
    def __init__(self, tracer: Tracer,
                 topo: str,
                 scheduler: str,
                 allocator: str,
                 logDir: str,
                 logLevel: str = "DEBUG",
                 enableCrux: bool = False,
                 logStage: bool = False,
                 adaptiveThreshold: int = 500,
                 ckptOverhead: bool = False,
                 ckptAlpha: float = 30,
                 ckptBeta: float = 0,
                 rescheduleRatio: float = 1.0,
                 reschedulerPlus: bool = False,
                 networkModel: str = "coarse",
                 routing: str = "perfect",
                 oversub: float = 4,
                 saveGraphs: bool = False,
                 activationWindow: float = 300,
                 migrationOverhead: float = 10,
                 defragTimeLimit: float = 5,
                 migrationOverheadModel: str = "flat",
                 trackSolvableTime: bool = False):
        self.saveGraphs = saveGraphs
        self.ckptOverhead = ckptOverhead
        if allocator == "consolidation" and enableCrux:
            self.logFileName = f"{tracer.traceName}_{topo}_{scheduler}_crux"
        elif allocator == "rescheduler" and self.ckptOverhead:
            self.logFileName = f"{tracer.traceName}_{topo}_{scheduler}_{allocator}_ckpt_{ckptAlpha}_{ckptBeta}"
        elif allocator == "rescheduler" and rescheduleRatio != 1.0:
            self.logFileName = f"{tracer.traceName}_{topo}_{scheduler}_{allocator}_reschedule_{rescheduleRatio}"
        elif allocator == "rescheduler" and reschedulerPlus:
            self.logFileName = f"{tracer.traceName}_{topo}_{scheduler}_{allocator}+"
        else:
            self.logFileName = f"{tracer.traceName}_{topo}_{scheduler}_{allocator}"

        if networkModel == "flow":
            self.logFileName += f"_flow_{routing}_os{oversub:g}"

        self.logDir = logDir
        if not os.path.exists(self.logDir):
            os.makedirs(self.logDir)
        self.simLogger = add_file_logger(simLogger, logLevel=logLevel, fileName=f"{self.logDir}/log_{self.logFileName}")
        self.simLogger.info(f"Log file: {self.logDir}/log_{self.logFileName}")

        self.graphDir = os.path.join(self.logDir, f"graph_{self.logFileName}")
        if not os.path.exists(self.graphDir):
            os.makedirs(self.graphDir)
        self.simLogger.info(f"Graph file: {self.graphDir}")

        self.tracer = tracer

        self.topo = {"crux-single": create_crux_topo,
                     "lucid": create_lucid_topo,
                     "meta": create_meta_topo}[topo]()

        if scheduler == "fifo":
            self.scheduler = self.fifo_scheduler
        elif scheduler == "sjf":
            self.scheduler = self.sjf_scheduler
        elif scheduler == "tiresias":
            self.scheduler = self.tiresias_scheduler
        elif scheduler == "lucid":
            self.scheduler = self.lucid_scheduler
        else:
            raise ValueError(f"Invalid scheduler: {scheduler}")

        self.allocator = allocator
        self.cluster = Cluster(self.topo, self.allocator)
        self.enableCrux = enableCrux
        self.logStage = logStage
        self.adaptiveThreshold = adaptiveThreshold
        if adaptiveThreshold > 0:
            self.enableLazyProfiling = True
        else:
            self.enableLazyProfiling = False
        self.ckptAlpha = ckptAlpha
        self.ckptBeta = ckptBeta
        self.rescheduleRatio = rescheduleRatio
        self.networkModel = networkModel
        self.routing = routing
        self.oversub = oversub

        # ILP rescheduler state (design: 3-design.tex, procedure: mtree/flow_level_model_design.md §6.1)
        self.activationWindow = activationWindow
        self.migrationOverhead = migrationOverhead
        self.trackSolvableTime = trackSolvableTime
        if allocator in ("rescheduler", "monkeytree"):
            import ilp                                    # requires pulp; only for these allocators
            self.ilp = ilp
            self.ilpSkeleton = ilp.IlpSkeleton(self.topo)
        # MonkeyTree controller state (baseline; mtree/flow_level_model_design.md §6.2)
        self.defragTimeLimit = defragTimeLimit
        self.migrationOverheadModel = migrationOverheadModel
        self.migrationLog = []                            # (clock, jobId, numGpus, remainAtMigration, charge)
        self.clusterStateLog = []                         # (clock, pendingJobs, pendingGpus, runningJobs, usedGpus)
        self.controllerBusyUntil = 0.0                    # solve time is simulated time (serialized)
        self.pendingDefrag = None                         # Optimal plan awaiting enactment at busy-end
        if allocator == "monkeytree":
            assert networkModel == "flow", "monkeytree baseline requires --network-model flow"
            assert "num_flows" in tracer.df.columns, \
                "monkeytree baseline requires a flow-profile trace (mtree {lucid,crux}__* traces)"
            # Dual-level thresholds (simple MonkeyTree3): rack always; pod when the topo
            # has >1 pod. Single-pod fabrics (lucid/rail) stay rack-only automatically.
            # lambda = uplinks per ToR, so it uses the rack tier's own ratio, not the
            # end-to-end value (they differ once the fabric has more than one tier).
            r = netmodel.tier_ratio(oversub, netmodel.uplink_tiers(self.topo))
            self.mtreeLambda = max(1, round(self.topo.maxGpusPerRack / r))
            self.mtreeLambdaPod = None
            if len(self.topo.pods) > 1:
                # uplinks are cumulative (netmodel._num_uplinks): U_d = gpus(d) / r**d
                self.mtreeLambdaPod = max(1, round(self.topo.maxGpusPerPod / r**2))
            self.simLogger.info(
                f"MonkeyTree lambda: rack={self.mtreeLambda}"
                + (f" pod={self.mtreeLambdaPod}" if self.mtreeLambdaPod is not None
                   else " (single-pod; rack-only)"))
        self.pendingActivations: list[tuple[float, Job, int]] = []  # (wakeupTime, job, placementVersion)
        self.rescheduleStates: dict[int, RescheduleState] = {}
        # FIFO of contended arrivals that survived their observation window.
        # Only these jobs block later admissions; observation-window jobs do not.
        self.activatedRepairs: list[int] = []
        # resolution log: per job that ARRIVED contended (score>0). With
        # --track-solvable-time, also keep the first policy point at which a clean
        # reschedule plan is observed.
        self.resolutionTrack: dict = {}      # jobId -> contended/solvable/resolve clocks
        self.resolutionPending: set = set()  # tracked jobs still running & unresolved (scan set)
        self.solvabilityPending: set = set() # tracked jobs with no clean plan observed yet
        self.migrationCount = 0
        self.ilpSolveCount = 0

        # Initialize simulation variables
        self._clock = 0
        self.jobNum = self.tracer.job_num()
        self.runningJobs: dict[int, Job] = {}
        self.pendingJobs: list[Job] = []
        self.admissionQueueDirty = False

        # Initialize logging variables
        self.jobStateLog = []
        self.graphCounter = {}
        self.tmpPath = tempfile.mkdtemp(prefix="graph-cache-", dir=self.logDir)
        self.simLogger.info(f"Tmp path: {self.tmpPath}")

        if topo == "meta":
            self.clockInterval = 1000
        else:
            self.clockInterval = 10000

        if self.logStage:
            self.contentionGroups = {} # {(job1.id, job2.id): ContentionGroup, ...}
            self.jobStages = {} # {job.id: [(time, speed, contentJobs), ...]}

    ##############################################################
    # Loggers
    ##############################################################
    def log_job_state(self, job: Job):
        """
        Log the job state.
        """
        execTime = getattr(job, "runTime", 0.0) or (job.endTime - job.startTime)
        dedicatedFrac = (round(getattr(job, "dedicatedTime", 0.0) / execTime, 4)
                         if self.networkModel == "flow" and execTime > 0 else None)
        self.jobStateLog.append((job.jobId, job.numGpus, job.duration, job.submitTime,
                                 job.startTime, job.endTime, job.queueLength,
                                 getattr(job, "placementScore", None), len(job.racks) > 1,
                                 getattr(job, "migrations", 0), job.network_intensity,
                                 dedicatedFrac, round(getattr(job, "runTime", 0.0), 3),
                                 getattr(job, "admissionFreeNodes", None),
                                 getattr(job, "admissionNodeDemand", None)))


    def log_job_state_summary(self):
        """
        Log the job state summary.
        """
        self.df = pd.DataFrame(self.jobStateLog, columns=[
            "jobId", "numGpus", "duration", "submitTime", "startTime", "endTime",
            "queueLength", "placementScore", "spansRacks", "migrations",
            "networkIntensity", "dedicatedFrac", "runTime", "admissionFreeNodes",
            "admissionNodeDemand"])
        self.df.to_csv(f"{self.logDir}/summary_{self.logFileName}.csv", index=True)
        simLogger.info(f"Job state summary saved to {self.logDir}/summary_{self.logFileName}.csv")

    
    def save_contention_graph(self, coJobs: list[Job], contentNum: int):
        """
        Save the contention graph (debug visualization; expensive: dot dumps +
        pydot merge + graphviz subprocess on every contended join).
        """
        if not self.saveGraphs:
            return
        # if self.discountFactor > 0.99 or contentNum <= 1:
        if contentNum <= 1:
            return
        count = 0
        for job in coJobs:
            job.save_topo_tree_dot(f"{self.tmpPath}/{count}")
            count += 1
        # Merge graphs
        mergedGraph = merge_graphs([f"{self.tmpPath}/{i}" for i in range(0, count)])
        if contentNum in self.graphCounter:
            if self.graphCounter[contentNum] > 100:
                return
            else:
                self.graphCounter[contentNum] += 1
        else:
            self.graphCounter[contentNum] = 0
            # mkdir if not exists
            os.makedirs(f"{self.graphDir}/{contentNum}", exist_ok=True)
        simLogger.debug(f"Saving contention graph to {self.graphDir}/{contentNum}/{self.graphCounter[contentNum]}.png:")
        for job in coJobs:
            simLogger.debug(f"\t\t{job}")
        mergedGraph.write_png(f"{self.graphDir}/{contentNum}/{self.graphCounter[contentNum]}.png")
        mergedGraph.write_dot(f"{self.graphDir}/{contentNum}/{self.graphCounter[contentNum]}.dot")

    def save_contention_group_json(self):
        """
        Save the contention group to a json file.
        """
        # Convert contention groups to JSON-serializable format
        serializable_contention_groups = {}
        for content_job_ids, groups in self.contentionGroups.items():
            serializable_groups = []
            for group in groups:
                # Convert ContentionGroup to dict with serializable values
                serializable_group = [
                    group.jobId,
                    group.workloadModel,
                    group.workloadNetworkIntensity,
                    [str(n) for n in group.nodes.keys()]
                ]
                serializable_groups.append(serializable_group)
            serializable_contention_groups[str(content_job_ids)] = serializable_groups
        simLogger.info(f"Number of contention groups: {len(serializable_contention_groups)}")

        with open(f"{self.logDir}/contention_groups_{self.logFileName}.json", "w") as f:
            json.dump(serializable_contention_groups, f, indent=2)
        simLogger.info(f"Contention groups saved to {self.logDir}/contention_groups_{self.logFileName}.json")

    def save_job_stages_json(self):
        """
        Save the job stages to a json file.
        """
        with open(f"{self.logDir}/job_stages_{self.logFileName}.json", "w") as f:
            json.dump(self.jobStages, f, indent=2)
        simLogger.info(f"Job stages saved to {self.logDir}/job_stages_{self.logFileName}.json")


    ##############################################################
    # Network contention functions
    ##############################################################
    def update_link_bandwidth(self, nodeName: str, coJobs: list[Job]):
        """
        Update the link bandwidth for coJobs.
        """
        # bw = self.discountFactor ** math.sqrt(len(coJobs) - 1)
        # bw = self.discountFactor ** (len(coJobs) - 1)
        if self.enableCrux:
            productContentionBW = 1
            sumContentionBW = 0
            for job in coJobs:
                # productContentionBW *= job.workload.get_app_throughput()
                sumContentionBW += job.workload.get_app_throughput() ** 2
            # Set contention bandwidth for a job based on its own throughput.
            # The larger the throughput, the larger the contention bandwidth.

            # divideNum = productContentionBW ** (1 / len(coJobs))
            averageContentionBW = sumContentionBW / len(coJobs)

            for job in coJobs:
                otherSum = sum(other.workload.get_app_throughput() for other in coJobs if other.jobId != job.jobId and self.topo.ecmp_collision())
                job.workload.set_contention_bw(otherSum * (job.workload.get_app_throughput() ** 2) / averageContentionBW)
                simLogger.debug(f"{job}'s contention bandwidth set to {job.workload.get_contention_bw()} at {nodeName}")
                # Compute the contention slow down factor
                slowDownFactor = job.workload.slow_down_factor()
                job.get_topo_tree().set_weight_by_name(nodeName, slowDownFactor)
                simLogger.debug(f"{job}'s contention slow down factor set to {slowDownFactor} at {nodeName}")
        else:
            for job in coJobs:
                # Set the contention bandwidth as the sum of all other jobs' baseline bandwidth
                job.workload.set_contention_bw(sum(other.workload.get_app_throughput() for other in coJobs if other.jobId != job.jobId and self.topo.ecmp_collision()))
                simLogger.debug(f"{job}'s contention bandwidth set to {job.workload.get_contention_bw()} at {nodeName}")
                # Compute the contention slow down factor
                slowDownFactor = job.workload.slow_down_factor()
                job.get_topo_tree().set_weight_by_name(nodeName, slowDownFactor)
                simLogger.debug(f"{job}'s contention slow down factor set to {slowDownFactor} at {nodeName}")

    def update_speed_on_join(self, job: Job):
        """
        Update the job speed on join.
        """
        updatedJobs = []
        contentNum = 0
        # check node level contention
        if len(job.nodes) > 1: # This job cross two nodes
            for node in job.nodes.keys():
                if len(node.jobs) > 1: # This node has other jobs
                    coNodeJobs = [job]
                    for other in node.jobs:
                        other = self.runningJobs[other]
                        if (other.jobId != job.jobId) and (len(other.nodes) > 1): # This other job also cross two nodes
                            coNodeJobs.append(other) # Used for update weight
                            job.coNodeJobs.add(other)
                            other.coNodeJobs.add(job)
                            if job not in updatedJobs:
                                updatedJobs.append(job)
                            if other not in updatedJobs:
                                updatedJobs.append(other)
                    # Deal with coNodeJobs
                    self.update_link_bandwidth(node.name, coNodeJobs)
                    contentNum = max(contentNum, len(coNodeJobs))
        # check rack level contention
        if len(job.racks) > 1: # This job cross two racks
            for rack in sorted(job.racks, key=lambda d: d.name):
                if len(rack.jobs) > 1: # This rack has other jobs
                    coRackJobs = [job]
                    for other in rack.jobs:
                        other = self.runningJobs[other]
                        if (other.jobId != job.jobId) and (len(other.racks) > 1): # This other job also cross two racks
                            coRackJobs.append(other) # Used for update weight
                            job.coRackJobs.add(other)
                            other.coRackJobs.add(job)
                            if job not in updatedJobs:
                                updatedJobs.append(job)
                            if other not in updatedJobs:
                                updatedJobs.append(other)
                    # Deal with coRackJobs
                    self.update_link_bandwidth(rack.name, coRackJobs)
                    contentNum = max(contentNum, len(coRackJobs))
        # check pod level contention
        if len(job.pods) > 1: # This job cross two pods
            for pod in sorted(job.pods, key=lambda d: d.name):
                if len(pod.jobs) > 1: # This pod has other jobs
                    coPodJobs = [job]
                    for other in pod.jobs:
                        other = self.runningJobs[other]
                        if (other.jobId != job.jobId) and (len(other.pods) > 1): # This other job also cross two pods
                            coPodJobs.append(other) # Used for update weight
                            job.coPodJobs.add(other)
                            other.coPodJobs.add(job)
                            if job not in updatedJobs:
                                updatedJobs.append(job)
                            if other not in updatedJobs:
                                updatedJobs.append(other)
                    # Deal with coPodJobs
                    self.update_link_bandwidth(pod.name, coPodJobs)
                    contentNum = max(contentNum, len(coPodJobs))
        # check superpod level contention
        if len(job.superpods) > 1: # This job cross two superpods
            for superpod in sorted(job.superpods, key=lambda d: d.name):
                if len(superpod.jobs) > 1: # This superpod has other jobs
                    coSuperpodJobs = [job]
                    for other in superpod.jobs:
                        other = self.runningJobs[other]
                        if (other.jobId != job.jobId) and (len(other.superpods) > 1): # This other job also cross two superpods
                            coSuperpodJobs.append(other) # Used for update weight
                            job.coSuperpodJobs.add(other)
                            other.coSuperpodJobs.add(job)
                            if job not in updatedJobs:
                                updatedJobs.append(job)
                            if other not in updatedJobs:
                                updatedJobs.append(other)
                    # Deal with coSuperpodJobs
                    self.update_link_bandwidth(superpod.name, coSuperpodJobs)
                    contentNum = max(contentNum, len(coSuperpodJobs))
        # update speed based on new bandwidth
        for j in updatedJobs:
            oldSpeed = j.get_speed()
            j.update_speed()
            if j.jobId != job.jobId:
                self.log_stage(j) # for logging stage
            # job.visualize_topo_tree()
            simLogger.debug(f"{j}'s speed degraded from {oldSpeed} to {j.get_speed()}")

        # Use updatedJobs to save contention graph
        self.save_contention_graph(updatedJobs, contentNum)
        return updatedJobs, contentNum


    def update_speed_on_leave(self, job: Job):
        """
        Update the job speed on leave.
        """
        if len(job.coNodeJobs) > 0: # This job has coNodeJobs
            for node in job.nodes.keys(): # Check each node
                jobsOnNode = [j for j in job.coNodeJobs if j.jobId in node.jobs]
                if len(jobsOnNode) > 0:
                    self.update_link_bandwidth(node.name, jobsOnNode)
        if len(job.coRackJobs) > 0: # This job has coRackJobs
            for rack in sorted(job.racks, key=lambda d: d.name): # Check each rack
                jobsOnRack = [j for j in job.coRackJobs if j.jobId in rack.jobs]
                if len(jobsOnRack) > 0:
                    self.update_link_bandwidth(rack.name, jobsOnRack)
        if len(job.coPodJobs) > 0: # This job has coPodJobs
            for pod in sorted(job.pods, key=lambda d: d.name): # Check each pod
                jobsOnPod = [j for j in job.coPodJobs if j.jobId in pod.jobs]
                if len(jobsOnPod) > 0:
                    self.update_link_bandwidth(pod.name, jobsOnPod)
        if len(job.coSuperpodJobs) > 0: # This job has coSuperpodJobs
            for superpod in sorted(job.superpods, key=lambda d: d.name): # Check each superpod
                jobsOnSuperpod = [j for j in job.coSuperpodJobs if j.jobId in superpod.jobs]
                if len(jobsOnSuperpod) > 0:
                    self.update_link_bandwidth(superpod.name, jobsOnSuperpod)

        # Restore the job speed to 1.0 in case of preemption
        job.set_speed(1.0)

        # update speed based on new bandwidth
        allOtherJobs = job.coNodeJobs.union(job.coRackJobs).union(job.coPodJobs).union(job.coSuperpodJobs)
        for otherJob in allOtherJobs:
            oldSpeed = otherJob.get_speed()
            otherJob.update_speed()
            # job.visualize_topo_tree()
            simLogger.debug(f"{otherJob}'s speed restored from {oldSpeed} to {otherJob.get_speed()}")
        
        # Remove this job from all its coJobs
        for other in job.coNodeJobs:
            other.coNodeJobs.remove(job)
        for other in job.coRackJobs:
            other.coRackJobs.remove(job)
        for other in job.coPodJobs:
            other.coPodJobs.remove(job)
        for other in job.coSuperpodJobs:
            other.coSuperpodJobs.remove(job)

        # After other jobs are updated, log the stage
        for otherJob in allOtherJobs:
            self.log_stage(otherJob) # for logging stage

        # Clear the contended jobs
        job.coNodeJobs.clear()
        job.coRackJobs.clear()
        job.coPodJobs.clear()
        job.coSuperpodJobs.clear()

        # mainly for rescheduling
        self.log_stage(job)

        return


    def get_all_contented_jobs(self, job: Job):
        """
        Get all contended jobs for a job, including itself.
        """
        contentJobs = job.coNodeJobs.union(job.coRackJobs).union(job.coPodJobs).union(job.coSuperpodJobs)
        contentJobs.add(job)
        return contentJobs.copy()

    def log_contention_group(self, job: Job):
        """
        Log the contention group.
        """
        if job.get_speed() < 1.0:
            contentJobIds = tuple(sorted([j.jobId for j in job.stageContentJobs]))
            assert len(contentJobIds) > 1, f"Contented jobs should be at least 2, but got {contentJobIds}"
            if contentJobIds not in self.contentionGroups:
                self.contentionGroups[contentJobIds] = []
                for job in job.stageContentJobs:
                    _group = ContentionGroup(job)
                    self.contentionGroups[contentJobIds].append(_group)

    def log_stage(self, job: Job):
        """
        Log the stage.
        """
        if self.logStage:
            if job.get_speed() == job.stageSpeed:
                return
            else:
                _stageTime = self._clock - job.stageStartTime
                if _stageTime == 0:
                    return
                job.stages.append((_stageTime, job.stageSpeed, sorted([j.jobId for j in job.stageContentJobs])))
                job.stageStartTime = self._clock
                job.stageContentJobs = self.get_all_contented_jobs(job)
                job.stageSpeed = job.get_speed()
                self.log_contention_group(job)

    ##############################################################
    # Rescheduler
    ##############################################################
    def reschedule(self, updatedJobs: list[Job], contentNum: int):
        """
        Reschedule the contented jobs.
        """
        if len(updatedJobs) == 0:
            return
        
        # TODO: update based on all benefit!
        # Based on the first job (the newly joined job), check the preemption overhead
        T = self.adaptiveThreshold # threshold
        if self.enableLazyProfiling and (updatedJobs[0].get_duration() <= T):
            simLogger.debug(f"Skip {updatedJobs[0]} with {self.ckpt_overhead(updatedJobs[0])} seconds overhead")
            return
        
        # Randomly skip rescheduling based on reschedule_ratio
        if self.rescheduleRatio != 1.0 and random.random() > self.rescheduleRatio:
            simLogger.debug(f"Skip rescheduling for {','.join([str(job) for job in updatedJobs])}")
            return

        simLogger.debug(f"Rescheduling {','.join([str(job) for job in updatedJobs])}")

        speedLog = {}
        # simLogger.debug(f"Before rescheduling")
        for job in updatedJobs:
            speedLog[job] = job.get_speed()
        # simLogger.debug(f"Speed log: {speedLog}")

        """ 1. Record node information """
        # Record all nodes taken by updatedJobs
        nodesTaken = []
        for job in updatedJobs:
            for node in job.nodes.keys():
                nodesTaken.append(node)
        # Add all free nodes in the cluster
        nodesTaken.extend(self.cluster.available_nodes())

        # Group nodes based on their parent racks
        def _group_nodes_by_rack(nodes: list[Node]):
            nodesGroupedByRack = {}
            for node in nodes:
                if node.parent not in nodesGroupedByRack:
                    nodesGroupedByRack[node.parent] = []
                nodesGroupedByRack[node.parent].append(node)
            rackList = list(nodesGroupedByRack.values()) # List of lists of nodes
            numList = []
            for rack in rackList:
                num = sum(node.total_gpus() for node in rack) # This line assumes a job takes all the GPUs of a node.
                numList.append(num)
            return rackList, numList

        """ 2. Release the jobs """
        # Release all jobs in updatedJobs
        for idx, job in enumerate(updatedJobs):
            self.update_speed_on_leave(job)
            job.release_allocated_nodes()
            job.reset_for_preemption()
            # Skip the first (current) job
            job.set_remain(job.get_remain() + self.ckpt_overhead(job))
            # Remove the job from runningJobs so that it can be scheduled again with scheduler
            self.runningJobs.pop(job.jobId)

        """ 3. Sort the jobs """
        # Sort updatedJobs by GPU number x network intensity x remaining time
        # Here, we use remaining time directly. In reality, we should estimate it -> TODO
        updatedJobs.sort(key=lambda x: x.get_num_gpus() * x.workload.get_app_throughput(), reverse=True)

        """ 4. Allocate the jobs """
        def _update_job_state(job: Job, allocatedGpus: dict[Node, int], nodesTaken: list[Node]):
            assert reserve_multi_node_allocation(job.jobId, allocatedGpus)
            job.add_allocated_nodes(allocatedGpus)
            job.create_topo_tree()
            self.runningJobs[job.jobId] = job
            newUpdatedJobs, newContentNum = self.update_speed_on_join(job)
            for node in allocatedGpus.keys():
                if node in nodesTaken:
                    nodesTaken.remove(node)
            return

        # Allocate the jobs
        def _allocate_subset_sum(_updatedJobs: list[Job], _nodesTaken: list[Node]):
            remainingJobs = []
            for job in _updatedJobs:
                # Generate the required format for subset sum
                rackList, numList = _group_nodes_by_rack(_nodesTaken)
                simLogger.debug(f"Solving {job} with numList {numList}")
                solution = subset_sum_with_solution(numList, job.get_num_gpus())

                allocatedGpus = {}
                if solution is not None:
                    # Found a solution
                    simLogger.debug(f"subset_sum: Scheduling {job} with solution {solution}")
                    for idx, num in solution.items():
                        rack = rackList[idx]
                        for node in rack:
                            numToAllocate = min(num, node.available_gpus(nodeLevel=True))
                            _allocatedGpus = node.allocate_gpus(job.jobId, numToAllocate)
                            if _allocatedGpus is None:
                                simLogger.error(f"Failed to allocate {numToAllocate} GPUs for {job} on node {node} with {node.available_gpus()} GPUs left")
                                break
                            allocatedGpus.update(_allocatedGpus)
                            num -= numToAllocate
                            if num <= 0:
                                break
                        assert num == 0, f"Failed to allocate GPUs for {job} on rack {rack}"

                    # Update job state
                    _update_job_state(job, allocatedGpus, _nodesTaken)
                else:
                    remainingJobs.append(job)
            return remainingJobs

        def _allocate_single_subnet(_updatedJobs: list[Job], _nodesTaken: list[Node]):
            remainingJobs = []

            _updatedJobs.sort(key=lambda x: x.get_num_gpus())

            for job in _updatedJobs:
                rackList, numList = _group_nodes_by_rack(_nodesTaken)
                simLogger.debug(f"Allocating {job} with numList {numList}")

                # Check whether there is a rack with enough GPUs
                if max(numList) >= job.get_num_gpus():
                    allocatedGpus = {}
                    requiredGpus = job.get_num_gpus()

                    # Find the rack with enough GPUs
                    rackList.sort(key=lambda x: sum(node.available_gpus(nodeLevel=True) for node in x)) # Sort rackList by available GPUs
                    for rack in rackList:
                        # Check from the least available GPUs to the most available GPUs
                        if sum(node.available_gpus(nodeLevel=True) for node in rack) >= requiredGpus:
                            simLogger.debug(f"single_subnet: Found rack {rack[0].parent.name} with enough GPUs for {job}!")
                            for node in rack:
                                numToAllocate = min(requiredGpus, node.available_gpus(nodeLevel=True))
                                _allocatedGpus = node.allocate_gpus(job.jobId, numToAllocate)
                                if _allocatedGpus is None:
                                    simLogger.error(f"Failed to allocate {numToAllocate} GPUs for {job} on node {node} with {node.available_gpus()} GPUs left")
                                    break
                                allocatedGpus.update(_allocatedGpus)
                                requiredGpus -= numToAllocate
                                if requiredGpus <= 0:
                                    break
                            assert requiredGpus == 0, f"Failed to allocate GPUs for {job} on rack {rack}"
                            break

                    # Update job state
                    _update_job_state(job, allocatedGpus, _nodesTaken)
                else:
                    remainingJobs.append(job)
            
            return remainingJobs

        def _allocate_contention_aware(_updatedJobs: list[Job], _nodesTaken: list[Node]):
            _updatedJobs.sort(key=lambda x: x.get_num_gpus() * x.workload.get_app_throughput(), reverse=True)
            for job in _updatedJobs:
                simLogger.debug(f"contention_aware: Allocating {job} with contention-aware allocator")
                allocatedGpus = self.cluster.allocate_gpus(job, self.runningJobs)
                if allocatedGpus is not None:
                    _update_job_state(job, allocatedGpus, _nodesTaken)
                else:
                    simLogger.debug(f"No rack with enough GPUs for {job}!")
            return

        # Call the function
        remainingJobs = _allocate_subset_sum(updatedJobs, nodesTaken)
        if len(remainingJobs) > 0:
            remainingJobs = _allocate_single_subnet(remainingJobs, nodesTaken)
        if len(remainingJobs) > 0:
            _allocate_contention_aware(remainingJobs, nodesTaken)

        """ 5. Log the speed and overhead """
        simLogger.debug(f"Speed of Before -> After rescheduling")
        for job in updatedJobs:
            simLogger.debug(f"\t\t{job}: {speedLog[job]} -> {job.get_speed()}")

        allBenefit = 0
        allOverhead = 0
        for job in updatedJobs:
            if self.enableLazyProfiling:
                allBenefit += max(job.get_duration() - T, 0) * job.get_num_gpus() * (job.get_speed() - speedLog[job])
            else:
                allBenefit += job.get_duration() * job.get_num_gpus() * (job.get_speed() - speedLog[job])
            allOverhead += self.ckpt_overhead(job) * job.get_num_gpus()
        simLogger.debug(f"migration_overhead: {allOverhead}")
        simLogger.debug(f"rescheduling_benefit: {allBenefit}")


    ##############################################################
    # Schedulers
    ##############################################################
    # FIFO scheduler
    def fifo_scheduler(self, flagNewJob=False):
        # Sort pending jobs by submit time
        if flagNewJob:
            self.pendingJobs.sort(key=lambda x: x.submitTime)

    # SJF scheduler
    def sjf_scheduler(self, flagNewJob):
        # Sort pending jobs by duration
        if flagNewJob:
            self.pendingJobs.sort(key=lambda x: x.duration)

    def ckpt_overhead(self, job):
        """Calculate migration overhead using alpha-beta model.

        Migration overhead = alpha + beta * f(nodes)

        Where:
        - alpha: Fixed overhead (JIT compilation, model loading, etc.)
        - beta: Per-node scaling overhead (NCCL group initialization)
        - f(nodes): Node scaling function, here (max(gpu_num - 16, 0) // 8)

        Recommended values (based on 4.94B LLaMA profiling, TP=8):
        ┌─────────────────┬─────────┬──────────┬─────────────────────────────┐
        │ Mode            │ Alpha   │ Beta     │ Notes                       │
        ├─────────────────┼─────────┼──────────┼─────────────────────────────┤
        │ Blocking        │ 7.0     │ 0.8      │ Full init on critical path  │
        │ (naive)         │         │          │ - JIT: ~5.6s (fixed)        │
        │                 │         │          │ - Model load: ~0.6s (fixed) │
        │                 │         │          │ - NCCL: scales with nodes   │
        ├─────────────────┼─────────┼──────────┼─────────────────────────────┤
        │ Overlapped      │ 0.6     │ 0.0      │ NCCL+JIT overlapped with    │
        │ (staged init)   │         │          │ previous job's execution    │
        │                 │         │          │ - Only Stage3 on crit path  │
        │                 │         │          │ - Model build: ~0.15s       │
        │                 │         │          │ - Checkpoint load: ~0.48s   │
        ├─────────────────┼─────────┼──────────┼─────────────────────────────┤
        │ Serving         │ 0.0001  │ 0.0      │ Only last KV slice transfer │
        │ (overlapped)    │         │          │ - NCCL+JIT pre-initialized  │
        │                 │         │          │ - KV cache pre-transferred  │
        └─────────────────┴─────────┴──────────┴─────────────────────────────┘

        Example usage:
            --ckpt-alpha 7.0 --ckpt-beta 0.8   # Blocking (naive) migration
            --ckpt-alpha 0.6 --ckpt-beta 0     # Overlapped (staged) migration
        """
        gpu_num = job.get_num_gpus()
        return self.ckptAlpha + self.ckptBeta * (max(gpu_num - 16, 0) // 8)

    def tiresias_ckpt_overhead(self, job):
        """Preemption Overhead Note

        ckpt_overhead = checkpoint_time + job_cold_start_time;

        Average preemption overhead measured by Tiresias (Section 5.2.4): 62s (13724/221)

        We use an optimistic estimation for each job preemption.
        """
        gpu_num = job.get_num_gpus()
        if gpu_num <= 8:
            return 40
        else:
            # return 40 + 5 * (gpu_num // 8)
            return 60

    # Tiresias scheduler
    def tiresias_scheduler(self, flagNewJob):
        # Refer to Lucid and Pollux
        # Event-driven clock: fire once per crossed 60s boundary -- a float clock almost
        # never lands exactly on % 60 == 0 (same fix as the heartbeat).
        epoch = int(self._clock // 60)
        if epoch <= getattr(self, "_tiresiasEpoch", -1):
            return
        self._tiresiasEpoch = epoch

        # Discretize jobs into high and low priority queues
        high_priority = []
        low_priority = []
        discretize_threshold = 18000  # Tiresias default threshold

        allJobs = self.pendingJobs + list(self.runningJobs.values())
        for job in allJobs:
            if job.priority > discretize_threshold:
                low_priority.append(job)
            else:
                high_priority.append(job)

        # Sort each queue by submit time (FIFO within each priority level)
        high_priority.sort(key=lambda x: x.submitTime)
        low_priority.sort(key=lambda x: x.submitTime)
        self.pendingJobs = high_priority + low_priority

        quota = self.cluster.total_gpus()
        jobsToPreempt = []
        jobsToRemoveFromPending = []
        for job in self.pendingJobs:
            demand = self.cluster.reserved_gpu_demand(job)
            if demand <= quota:
                quota -= demand
                if job.get_status() == "running":
                    jobsToRemoveFromPending.append(job)
            elif job.get_status() == "running":
                simLogger.debug(f"[{self._clock}] {demand} reserved GPUs > {quota}")
                jobsToPreempt.append(job)

        for job in jobsToRemoveFromPending:
            self.pendingJobs.remove(job)

        # Preempt jobs. State switch order matters:
        #   legacy speed update BEFORE release (it walks the co-job structures);
        #   release decrements the crossing counters (inside release_allocated_nodes);
        #   reset clears nodes/racks/speed so a later re-placement starts clean;
        #   flow speeds recompute ONCE after all releases (departures free links).
        for job in jobsToPreempt:
            simLogger.debug(f"[{self._clock}] Preempting {job}")
            job.set_ckpt_time(job.get_ckpt_time() + 1)
            job.set_status("preempted")
            if self.networkModel != "flow":
                self.update_speed_on_leave(job)      # legacy model only
            job.release_allocated_nodes()
            job.reset_for_preemption()
            job.set_remain(job.get_remain() + self.tiresias_ckpt_overhead(job))
            self.runningJobs.pop(job.jobId)
            if self.allocator == "rescheduler":
                self._clear_reschedule_state(job)

        if jobsToPreempt:
            if self.networkModel == "flow":
                self.refresh_network()
            if self.allocator == "rescheduler":
                self._scan_dissolutions()
                self._retry_reschedules()
            elif self.allocator == "scoring":
                self._scan_dissolutions()

    def lucid_scheduler(self, flagNewJob):
        if flagNewJob:
            for job in self.pendingJobs:
                """
                Here use duration instead of estimated time to completion.
                In other words, we assume perfect estimator in lucid.
                """
                job.priority = job.get_duration() * job.get_num_gpus()
            # Sort jobs by priority
            self.pendingJobs.sort(key=lambda x: x.priority)


    def refresh_network(self):
        """Flow model: recompute every running job's speed from the flow-level contention model."""
        netmodel.recompute_speeds(self.runningJobs, self.oversub, self.routing)

    def _placement_score(self, job):
        """Uplink-set score of a job's placement, all levels: for every domain the job crosses,
        the number of OTHER jobs also crossing it (read from the incremental crossingCount,
        which includes the job itself once placed). 0 = disjoint uplink set."""
        score = 0
        for levelAttr in ("racks", "pods", "superpods"):
            mine = getattr(job, levelAttr)
            if len(mine) > 1:
                score += sum(d.crossingCount - 1 for d in mine)
        return score

    ##############################################################
    # ILP rescheduler (procedure: mtree/flow_level_model_design.md §6.1)
    ##############################################################
    @staticmethod
    def _domains_for_nodes(nodes):
        """Domains occupied by an arbitrary (possibly hypothetical) node placement."""
        nodes = tuple(nodes)
        return {
            "racks": {node.parent for node in nodes},
            "pods": {node.parent.parent for node in nodes},
            "superpods": {node.parent.parent.parent for node in nodes},
        }

    def _overlap_neighbors(self, job, arrival, candidateDomains):
        """Jobs directly overlapping ``job`` under the candidate arrival placement."""
        neighbors = set()
        for levelAttr in ("racks", "pods", "superpods"):
            mine = (candidateDomains[levelAttr]
                    if job is arrival else getattr(job, levelAttr))
            if len(mine) <= 1:
                continue
            for domain in sorted(mine, key=lambda d: d.name):
                for otherId in sorted(set(domain.jobs)):
                    other = self.runningJobs.get(otherId)
                    if (other is not None and other is not job
                            and len(getattr(other, levelAttr)) > 1):
                        neighbors.add(other)
        return neighbors

    def _overlap_component(self, arrival, candidateNodes=None):
        """Full overlap-connected component containing the arrival.

        ``candidateNodes`` may describe a hypothetical release-time placement for the
        arrival; every other job is evaluated at its current placement.
        """
        candidate = tuple(candidateNodes or arrival.nodes.keys())
        candidateDomains = self._domains_for_nodes(candidate)
        component = {arrival}
        frontier = [arrival]
        while frontier:
            current = frontier.pop()
            for neighbor in self._overlap_neighbors(current, arrival, candidateDomains):
                if neighbor not in component:
                    component.add(neighbor)
                    frontier.append(neighbor)
        return tuple(sorted(component, key=lambda job: job.jobId))

    def _build_repair_scope(self, arrival, candidateNodes=None):
        """Construct fresh J and P around the selected arrival placement."""
        candidate = tuple(candidateNodes or arrival.nodes.keys())
        jobs = self._overlap_component(arrival, candidate)
        pool = set(candidate)
        for job in jobs:
            if job is not arrival:
                pool.update(job.nodes.keys())
        versions = {job.jobId: getattr(job, "placementVersion", 0) for job in jobs}
        return RepairScope(arrival, candidate, jobs, frozenset(pool), versions)

    def _solve_scope(self, scope, trigger, record=True):
        """Solve one immutable J/P instance and return ``(scope, result, clean)``."""
        res = self.ilp.solve_reschedule(
            self.ilpSkeleton, scope.jobs, scope.pool, cleanOnly=True,
            timeLimit=RESCHEDULE_CBC_TIME_LIMIT)
        if record:
            self.ilpSolveCount += 1
            self.ilpSolveTime = getattr(self, "ilpSolveTime", 0.0) + res["solveTime"]
            self.ilpMaxJ = max(getattr(self, "ilpMaxJ", 0), len(scope.jobs))
            stats = getattr(self, "ilpMethodStats", None)
            if stats is None:
                stats = self.ilpMethodStats = {}
            key = (res["method"], res["status"])
            cnt, tsum = stats.get(key, (0, 0.0))
            stats[key] = (cnt + 1, tsum + res["solveTime"])
            # per-solve record for offline analysis of instance scale vs outcome
            log = getattr(self, "ilpSolveLog", None)
            if log is None:
                log = self.ilpSolveLog = []
            log.append((self._clock, scope.arrival.jobId, trigger,
                        res["method"], res["status"],
                        round(res["solveTime"], 4), *res["scale"].values()))
        clean = res["status"] == "Optimal"
        simLogger.debug(f"[{self._clock}] ILP({trigger}) for {scope.arrival}: "
                        f"|J|={len(scope.jobs)} |P|={len(scope.pool)} "
                        f"method={res['method']} status={res['status']} in {res['solveTime']:.2f}s")
        return scope, res, clean

    def _solve_for(self, job, trigger, candidateNodes=None, record=True):
        """Construct a fresh closed scope around ``candidateNodes`` and solve it."""
        scope = self._build_repair_scope(job, candidateNodes)
        return self._solve_scope(scope, trigger, record)

    def _comm_intensive(self, job):
        return job.network_intensity != "low"

    def _clear_reschedule_state(self, job):
        """Forget the current repair instance; stale wakeups self-discard by version."""
        self.rescheduleStates.pop(job.jobId, None)
        queue = getattr(self, "activatedRepairs", None)
        if queue is not None:
            queue[:] = [jobId for jobId in queue if jobId != job.jobId]

    def _repair_queue(self):
        """Return the activated FIFO, repairing legacy/test state if necessary."""
        queue = getattr(self, "activatedRepairs", None)
        if queue is None:
            queue = self.activatedRepairs = []
        queue[:] = [jobId for jobId in queue
                    if jobId in self.rescheduleStates
                    and self.rescheduleStates[jobId].activated]
        queued = set(queue)
        for jobId, state in self.rescheduleStates.items():
            if state.activated and jobId not in queued:
                queue.append(jobId)
                queued.add(jobId)
        return queue

    def _active_repair(self):
        """Return the FIFO-head running repair, dropping stale terminal entries."""
        queue = self._repair_queue()
        while queue:
            jobId = queue[0]
            state = self.rescheduleStates.get(jobId)
            job = self.runningJobs.get(jobId)
            if state is not None and job is not None and job.get_status() == "running":
                return job, state
            self.rescheduleStates.pop(jobId, None)
            queue.pop(0)
        return None, None

    def _admission_blocked(self):
        """Only a post-window repair blocks allocation of later pending jobs."""
        job, _ = self._active_repair()
        return job is not None

    def _plan_valid(self, state):
        """Validate a plan against placement versions, demand, ownership, and uplinks."""
        if state.scope is None or state.plan is None:
            return False
        scope = state.scope
        jobs = scope.jobs
        jobIds = {job.jobId for job in jobs}
        if set(state.plan) != set(jobs):
            return False

        for job in jobs:
            if (self.runningJobs.get(job.jobId) is not job
                    or job.get_status() != "running"
                    or getattr(job, "placementVersion", 0) != scope.versions[job.jobId]):
                return False
            demand = max(1, -(-job.numGpus // self.topo.maxGpusPerNode))
            if len(state.plan[job]) != demand:
                return False

        plannedNodes = [node for job in jobs for node in state.plan[job]]
        if (len(plannedNodes) != len(set(plannedNodes))
                or any(node not in scope.pool for node in plannedNodes)):
            return False
        for node in plannedNodes:
            owners = node.jobs
            if not owners <= jobIds:
                return False

        # For each uplink used by the plan, subtract J's unchanged current
        # contribution from the maintained crossing count. Any remainder is an
        # outside crosser that invalidates the closure assumption for this plan.
        for job in jobs:
            planDomains = self._domains_for_nodes(state.plan[job])
            for levelAttr in ("racks", "pods", "superpods"):
                occupied = planDomains[levelAttr]
                if len(occupied) <= 1:
                    continue
                for domain in occupied:
                    inside = sum(
                        1 for other in jobs
                        if len(getattr(other, levelAttr)) > 1
                        and domain in getattr(other, levelAttr))
                    if domain.crossingCount - inside != 0:
                        return False
        return True

    def _direct_plan_state(self, job, candidate):
        """Snapshot an arrival-only zero-score plan for atomic validation."""
        candidate = tuple(candidate)
        scope = RepairScope(
            job, candidate, (job,), frozenset(candidate),
            {job.jobId: getattr(job, "placementVersion", 0)})
        return RescheduleState(scope, {job: list(candidate)}, activated=True)

    @staticmethod
    def _scope_complexity(scope):
        """Model-size proxy for geometric retries: jobs times participating racks."""
        racks = {node.parent for node in scope.pool}
        return max(1, len(scope.jobs) * len(racks))

    def _new_reschedule_state(self, scope, plan, activated=False,
                              repairStarted=False, solverExhausted=False,
                              lastJointComplexity=None):
        """Cache a joint-planning result and its geometric retry baseline."""
        return RescheduleState(scope, plan, activated=activated,
                               repairStarted=repairStarted,
                               solverExhausted=solverExhausted,
                               lastJointComplexity=lastJointComplexity,
                               observedVersion=scope.versions.get(scope.arrival.jobId))

    def _commit_if_valid(self, state, kind, extraPause=0.0):
        """Validate and commit without yielding; the event loop makes enactment atomic."""
        if not self._plan_valid(state):
            return False
        arrival = state.scope.arrival
        self._mark_solvable(arrival, kind)
        self._enact_plan(state.scope.jobs, state.plan, extraPause=extraPause)
        self._clear_reschedule_state(arrival)
        return True

    def _track_contended(self, job, J):
        """Record a job that arrived contended (score>0). Its resolution is stamped later,
        at the actual event that clears it -- migration or free dissolution. Observation
        only; nothing here influences scheduling."""
        rec = {
            "contendedClock": self._clock, "score": job.placementScore,
            "j0": len(J), "resolveClock": None, "resolveType": None}
        if self.trackSolvableTime:
            # Version policy semantics so runners reject incompatible old logs.
            rec.update({"solvabilityPolicyVersion": RESCHEDULING_POLICY_VERSION,
                        "solvableClock": None, "solvableType": None})
        self.resolutionTrack[job.jobId] = rec
        self.resolutionPending.add(job.jobId)
        if self.trackSolvableTime:
            self.solvabilityPending.add(job.jobId)

    def _mark_solvable(self, job, kind):
        """Stamp the first observed time when this contended job has a clean plan."""
        if not self.trackSolvableTime:
            return
        rec = self.resolutionTrack.get(job.jobId)
        if rec is not None and rec["solvableClock"] is None:
            rec["solvableClock"] = self._clock
            rec["solvableType"] = kind
            self.solvabilityPending.discard(job.jobId)

    def _resolve_tracked(self, job, kind):
        """Stamp a tracked job's resolution at the current clock (first stamp wins)."""
        self._mark_solvable(job, kind)
        rec = self.resolutionTrack.get(job.jobId)
        if rec is not None and rec["resolveClock"] is None:
            rec["resolveClock"] = self._clock
            rec["resolveType"] = kind
            self.resolutionPending.discard(job.jobId)

    def _scan_dissolutions(self):
        """A release or migration can drop a tracked job's score to 0 without moving it:
        its contention dissolved for free. Stamp those at the true event clock (this is
        the sub-window mass the deferred gate would otherwise hide)."""
        for jid in list(self.resolutionPending):
            job = self.runningJobs.get(jid)
            if job is not None and self._placement_score(job) == 0:
                self._resolve_tracked(job, "dissolved")
                if getattr(self, "allocator", None) == "rescheduler":
                    self._clear_reschedule_state(job)

    def _on_contended_placement(self, job):
        """Arrival placed with score>0: uniform first step already done (job runs at its
        min-score position). Observe only; planning begins after activation."""
        observedVersion = getattr(job, "placementVersion", 0)
        # Component discovery is diagnostic overlap tracking, not a planning snapshot.
        self._track_contended(job, self._overlap_component(job))
        self.rescheduleStates[job.jobId] = RescheduleState(
            None, None, observedVersion=observedVersion)
        self.pendingActivations.append((self._clock + self.activationWindow, job,
                                        observedVersion))

    def _attempt_activation_repair(self, job, state):
        """Try direct placement, then exactly one joint planning attempt."""
        state.repairStarted = True
        for _ in range(PLAN_RETRY_LIMIT):
            candidate = self.cluster.preview_disjoint_placement(job)
            if candidate is None:
                break
            direct = self._direct_plan_state(job, candidate)
            if self._commit_if_valid(direct, "wakeup_direct"):
                return

        scope, res, clean = self._solve_for(job, "wakeup")
        timedOut = res["method"] == "cbc" and res["status"] == "Not Solved"
        complexity = self._scope_complexity(scope)
        state = self._new_reschedule_state(
            scope, res["plan"] if clean else None, activated=True,
            repairStarted=True, solverExhausted=timedOut,
            lastJointComplexity=complexity)
        self.rescheduleStates[job.jobId] = state
        if clean and self._commit_if_valid(
                state, "wakeup", extraPause=res["solveTime"]):
            return
        # Admissions remain blocked. A later release may retry joint planning only
        # after the hypothetical model becomes at least 50% smaller.
        state.plan = None

    def _start_activated_repairs(self):
        """Start FIFO repairs until one remains unresolved or the queue empties."""
        while True:
            job, state = self._active_repair()
            if state is None or state.repairStarted:
                return
            self._attempt_activation_repair(job, state)
            if job.jobId in self.rescheduleStates:
                return

    def _process_activations(self):
        """③ Activate due jobs, then service only the FIFO repair head."""
        due = sorted((e for e in self.pendingActivations
                      if e[0] <= self._clock + 1e-9),
                     key=lambda e: (e[0], e[1].jobId))
        for entry in due:
            self.pendingActivations.remove(entry)
            _, job, ver = entry
            state = self.rescheduleStates.get(job.jobId)
            # This wakeup may belong to an older placement of the same preempted job.
            observedVersion = None if state is None else state.observedVersion
            if observedVersion is None and state is not None and state.scope is not None:
                observedVersion = state.scope.versions.get(job.jobId)
            if state is None or observedVersion != ver:
                continue
            if job.get_status() != "running":            # finished within window: short job
                self._clear_reschedule_state(job)
                continue
            if self._placement_score(job) == 0:           # contention dissolved by departures
                self._resolve_tracked(job, "dissolved")
                self._clear_reschedule_state(job)
                continue
            if not self._comm_intensive(job):             # comm-light: policy accepts contention
                # This is the end of rescheduling wait for a comm-light job.  The
                # policy deliberately declines migration, so a clean ILP plan is not
                # required for the m2 policy-solvability metric.
                self._mark_solvable(job, "accepted_low_impact")
                self._clear_reschedule_state(job)
                continue
            # multiplier-effect sweep knob (legacy semantics, flow-mode path): a
            # rescheduling opportunity proceeds with probability rescheduleRatio
            if self.rescheduleRatio != 1.0 and random.random() > self.rescheduleRatio:
                self._clear_reschedule_state(job)
                continue

            state.activated = True
            self._repair_queue()                 # append in sorted activation order

        self._start_activated_repairs()

    def _process_scoring_activations(self):
        """Scoring arm: classify due contended jobs exactly as the activation gate would,
        but never plan or migrate. Mirrors the first three tests of
        _process_activations so that the r=0 point of the multiplier curve is measured
        on the same basis as the rescheduled arms."""
        due = sorted((e for e in self.pendingActivations
                      if e[0] <= self._clock + 1e-9),
                     key=lambda e: (e[0], e[1].jobId))
        for entry in due:
            self.pendingActivations.remove(entry)
            _, job, ver = entry
            if getattr(job, "placementVersion", 0) != ver:   # stale wakeup
                continue
            if job.get_status() != "running":                # finished within window
                continue
            if self._placement_score(job) == 0:              # contention dissolved
                self._resolve_tracked(job, "dissolved")
                continue
            if not self._comm_intensive(job):                # policy declines migration
                self._mark_solvable(job, "accepted_low_impact")

    def _retry_reschedules(self):
        """② Retry direct placement, or a joint solve after a 50% scope shrink."""
        job, state = self._active_repair()
        if state is None:
            return
        if self._placement_score(job) == 0:
            self._resolve_tracked(job, "dissolved")
            self._clear_reschedule_state(job)
            return
        if not state.repairStarted:
            self._attempt_activation_repair(job, state)
            return

        for _ in range(PLAN_RETRY_LIMIT):
            candidate = self.cluster.preview_disjoint_placement(job)
            if candidate is None:
                break
            direct = self._direct_plan_state(job, candidate)
            if self._commit_if_valid(direct, "release_placement"):
                return

        preview = self.cluster.preview_scoring_placement(job)
        if preview is None:
            return
        candidate, _ = preview
        scope = self._build_repair_scope(job, candidate)
        complexity = self._scope_complexity(scope)
        baseline = state.lastJointComplexity
        if baseline is None and state.scope is not None:
            baseline = self._scope_complexity(state.scope)
        if baseline is None or complexity * 2 > baseline:
            return

        scope, res, clean = self._solve_scope(scope, "release_shrink")
        timedOut = res["method"] == "cbc" and res["status"] == "Not Solved"
        state = self._new_reschedule_state(
            scope, res["plan"] if clean else None, activated=True,
            repairStarted=True, solverExhausted=timedOut,
            lastJointComplexity=complexity)
        self.rescheduleStates[job.jobId] = state
        if clean and self._commit_if_valid(
                state, "release_shrink", extraPause=res["solveTime"]):
            return
        state.plan = None

    def _migration_charge(self, job):
        """Blocking time charged to a migrated job.

        flat: the 10 s both papers assume (MonkeyTree's 9.02 s testbed validation -- measured
        on ONE worker of a 4-node Llama3-8B, i.e. size-independent by extrapolation).
        scaled: destination re-init (NCCL groups + startup) grows with world size
        (TrainMover; our staged-init profiling: NCCL+JIT ~ 88% of init). Anchored on their
        own 32-GPU datum: 6.05 s size-invariant parts (ckpt/RDMA/cleanup, per-shard parallel)
        + 2.97 s NCCL/startup at 32 GPUs, scaled linearly in world size. Our rescheduler
        keeps the flat charge in both modes: overlapped migration (staged init) pre-launches
        NCCL+JIT on the destination, so its blocking residual is size-insensitive -- the flat
        10 s is a conservative ceiling for it."""
        if self.migrationOverheadModel == "flat" or self.allocator != "monkeytree":
            return self.migrationOverhead
        return 6.05 + 2.97 * max(1.0, job.numGpus / 32.0)

    def _enact_plan(self, J, plan, extraPause=0.0):
        """Overlapped migration: move the jobs of J whose node set changed to the ILP plan,
        charging each moved job the migration overhead. extraPause: the enactment solve's
        own duration (charged for symmetry with the serialized baseline)."""
        moved = [j for j in J if set(plan[j]) != set(j.nodes.keys())]
        for j in moved:
            if self.networkModel == "coarse":
                self.update_speed_on_leave(j)
            j.release_allocated_nodes()
            j.reset_for_preemption()
            self.runningJobs.pop(j.jobId)
        for j in moved:
            alloc = {}
            remaining = j.numGpus
            for node in plan[j]:
                take = min(remaining, node.available_gpus())
                alloc.update(node.allocate_gpus(j.jobId, take))
                remaining -= take
            assert remaining == 0, f"plan for {j} short of GPUs"
            assert reserve_multi_node_allocation(j.jobId, alloc)
            j.add_allocated_nodes(alloc)
            j.create_topo_tree()
            charge = self._migration_charge(j) + extraPause
            self.migrationLog.append((self._clock, j.jobId, j.numGpus,
                                      round(j.get_remain(), 1), round(charge, 2)))
            j.set_remain(j.get_remain() + charge)
            j.migrations = getattr(j, "migrations", 0) + 1
            self.runningJobs[j.jobId] = j
            if self.networkModel == "coarse":
                self.update_speed_on_join(j)
        for j in J:
            j.placementScore = self._placement_score(j)
        if self.networkModel == "flow" and moved:
            self.refresh_network()
        self.migrationCount += len(moved)
        # resolution log: physically moved tracked jobs are 'migrated'; any tracked job
        # whose score just fell to 0 without moving (a co-tenant left the plan) is 'dissolved'
        for j in moved:
            self._resolve_tracked(j, "migrated")
        self._scan_dissolutions()
        if self.allocator == "rescheduler":
            for j in J:
                self._clear_reschedule_state(j)
        simLogger.debug(f"[{self._clock}] Migrated {len(moved)}/{len(J)} jobs: "
                        f"{','.join(str(j) for j in moved)}")

    ##############################################################
    # MonkeyTree controller (baseline; mtree/flow_level_model_design.md §6.2)
    ##############################################################
    def _mtree_frag_jobs(self):
        """Jobs that cross a rack or (when dual-level) a pod — MonkeyTree's movable set."""
        return [j for j in self.runningJobs.values()
                if len(j.racks) > 1 or (self.mtreeLambdaPod is not None and len(j.pods) > 1)]

    def _mtree_check(self):
        """Post-placement controller check: if any rack (or pod, when dual-level) exceeds
        its fragmentation threshold, solve the defrag ILP. The solve is charged to the
        simulated clock and serializes scheduling (a plan is invalidated by any placement
        change)."""
        rackFrag = max((rk.flowCrossingCount for rk in self.topo.racks), default=0)
        if rackFrag <= self.mtreeLambda:
            if self.mtreeLambdaPod is None:
                return
            podFrag = max((p.flowCrossingCount for p in self.topo.pods), default=0)
            if podFrag <= self.mtreeLambdaPod:
                return
        res = self.ilp.solve_defrag(self.ilpSkeleton, self._mtree_frag_jobs(),
                                    self.mtreeLambda, timeLimit=self.defragTimeLimit,
                                    lamPod=self.mtreeLambdaPod)
        self.ilpSolveCount += 1
        self.ilpSolveTime = getattr(self, "ilpSolveTime", 0.0) + res["solveTime"]
        stats = getattr(self, "ilpMethodStats", None)
        if stats is None:
            stats = self.ilpMethodStats = {}
        key = (res["method"], res["status"])
        cnt, tsum = stats.get(key, (0, 0.0))
        stats[key] = (cnt + 1, tsum + res["solveTime"])
        log = getattr(self, "ilpSolveLog", None)
        if log is None:
            log = self.ilpSolveLog = []
        log.append((self._clock, -1, "defrag", res["method"], res["status"],
                    round(res["solveTime"], 4), *res["scale"].values()))
        # controller busy for the (real) solve duration; scheduling held meanwhile
        self.controllerBusyUntil = self._clock + res["solveTime"]
        self.pendingDefrag = res["plan"] if res["status"] == "Optimal" else None
        simLogger.debug(f"[{self._clock}] mtree defrag: {res['method']}/{res['status']} "
                        f"moves={res['objective']} busy {res['solveTime']:.2f}s")

    def _mtree_enact(self):
        """Busy-window ended: enact the pending plan. Jobs that completed during the solve
        are dropped (completions only free capacity; they cannot break the plan)."""
        plan = {j: nodes for j, nodes in self.pendingDefrag.items()
                if j.jobId in self.runningJobs}
        self.pendingDefrag = None
        if plan:
            self._enact_plan(list(plan.keys()), plan)

    def _allocate_pending_jobs(self, flagNewJob):
        """Allocate schedulable jobs unless an activated repair holds admission."""
        if self.allocator == "rescheduler" and self._admission_blocked():
            self.admissionQueueDirty = (getattr(self, "admissionQueueDirty", False)
                                        or flagNewJob)
            return []
        queueChanged = flagNewJob or getattr(self, "admissionQueueDirty", False)
        self.admissionQueueDirty = False
        self.scheduler(queueChanged)
        jobToUpdate = []
        for job in self.pendingJobs:
            if self._clock + 1e-9 < self.controllerBusyUntil:
                break
            assert job.get_status() == "pending" or job.get_status() == "preempted"
            # Capture the exact empty-node capacity at the allocation decision.  A
            # post-event cluster-state row cannot reconstruct this when releases and
            # placements share a timestamp, and usedGpus/GPUs-per-node is not an
            # empty-node count when nodes are partially occupied or reserved.
            freeNodesBefore = len(self.cluster.available_nodes())
            allocatedGpus = self.cluster.allocate_gpus(job, self.runningJobs)
            if allocatedGpus is None:
                break
            if job.admissionFreeNodes is None:
                job.admissionFreeNodes = freeNodesBefore
                job.admissionNodeDemand = len(allocatedGpus)
            job.add_allocated_nodes(allocatedGpus)
            job.create_topo_tree()
            self.runningJobs[job.jobId] = job
            jobToUpdate.append(job)
        return jobToUpdate

    ##############################################################
    # Runner
    ##############################################################
    def run(self):
        # Run simulation
        simLogger.info(f"Starting simulation with {self.jobNum} jobs")
        simLogger.info(f"Trace: {self.tracer.traceName} x {self.tracer.roundNum}")
        simLogger.info(f"Topology: {self.topo}")
        simLogger.info(f"Scheduler: {self.scheduler.__name__}")
        simLogger.info(f"Allocator: {self.allocator}")
        simLogger.info(f"Enable Crux: {self.enableCrux}")
        simLogger.info(f"Lazy Profiling: {self.enableLazyProfiling}")
        simLogger.info(f"Log Stage: {self.logStage}")
        simLogger.info(f"Ckpt Alpha: {self.ckptAlpha}")
        simLogger.info(f"Ckpt Beta: {self.ckptBeta}")
        simLogger.info(f"Reschedule Ratio: {self.rescheduleRatio}")
        if self.allocator == "rescheduler":
            simLogger.info(
                f"Rescheduling policy version: {RESCHEDULING_POLICY_VERSION}")
            simLogger.info(
                f"Reschedule CBC time limit: {RESCHEDULE_CBC_TIME_LIMIT}s")

        # Check new and end jobs
        count = 0
        profilingOverhead = 0
        simLogger.info(f"Start running {self.jobNum} jobs")
        while count < self.jobNum:
            flagNewJob = False
            # 0. Event-driven clock: jump to the next event (next arrival or next completion),
            #    instead of stepping +1 every second.
            next_arrival = self.tracer.peek_next_time()
            next_completion = min((j.remain / j.get_speed() for j in self.runningJobs.values()),
                                  default=float("inf"))
            next_wakeup = min((e[0] for e in self.pendingActivations), default=float("inf"))
            next_busy = self.controllerBusyUntil if self.controllerBusyUntil > self._clock + 1e-9 \
                else float("inf")
            t_next = min(next_arrival, self._clock + next_completion, next_wakeup, next_busy)
            if t_next == float("inf"):
                break
            # Assign (not +=): landing exactly on next_arrival pairs with issue()'s <= check,
            # and avoids float stalls when dt is smaller than the clock's ulp.
            dt = max(t_next - self._clock, 0.0)
            self._clock = max(t_next, self._clock)
            # 1. Check and release end jobs
            jobToRemove = []
            for jobId, job in self.runningJobs.items():
                # step further (advance progress over the elapsed interval dt)
                job.remain -= job.get_speed() * dt
                # wall time actually spent RUNNING (includes migration pauses, excludes
                # preempted-out and queued periods) -- utilization denominator under
                # preemptive policies, where endTime-startTime over-counts
                job.runTime = getattr(job, "runTime", 0.0) + dt
                if self.networkModel == "flow" and getattr(job, "_dedicated", False):
                    # time spent with every one of its flows on an exclusive uplink
                    job.dedicatedTime = getattr(job, "dedicatedTime", 0.0) + dt

                if job.remain <= 1e-6:
                    simLogger.debug(f"[{self._clock}] {job} finished")
                    # Release resources
                    if self.networkModel == "coarse":
                        self.update_speed_on_leave(job)
                    job.release_allocated_nodes()
                    job.set_status("finished")
                    job.set_end_time(self._clock)
                    self.log_job_state(job)
                    jobToRemove.append(job)
                    # finished while still contended (never migrated/dissolved): leave its
                    # resolution record unresolved, drop it from the dissolution scan set
                    self.resolutionPending.discard(jobId)
                    self.solvabilityPending.discard(jobId)
                    if self.logStage:
                        _stageTime = self._clock - job.stageStartTime
                        if _stageTime == 0:
                            return
                        job.stages.append((_stageTime, job.stageSpeed, sorted([j.jobId for j in job.stageContentJobs])))
                        self.jobStages[job.jobId] = job.stages

                    # For logging
                    count += 1
                    if count % 100 == 0:
                        content = 0
                        for job in self.runningJobs.values():
                            if job.get_speed() < 0.99:
                                content += job.get_num_gpus()
                        simLogger.debug(f"{self._clock} : {content} GPUs are under 99% speed")
                        simLogger.debug(f"STAT: [{self._clock}] Available GPUs: {self.cluster.available_gpus()}; Node GPUs: {self.cluster.available_gpus(nodeLevel=True)}")
                    if count % 1000 == 0:
                        simLogger.info(f"SUMMARY: [{self._clock}] Finished {count}/{self.jobNum} jobs")
                else:
                    # Update priority for tiresias (time-weighted by the elapsed interval)
                    job.priority += job.get_num_gpus() * dt

            for job in jobToRemove:
                self.runningJobs.pop(job.jobId)

            # 1b. Rescheduler hooks: rebase activated repairs after releases, then wakeups.
            if self.allocator == "rescheduler":
                if jobToRemove:
                    self._scan_dissolutions()   # stamp free dissolutions at this release clock
                    self._retry_reschedules()
                self._process_activations()
            elif self.allocator == "scoring":
                if jobToRemove:
                    self._scan_dissolutions()   # observation only; no repair for this arm
                self._process_scoring_activations()
            # 1c. MonkeyTree: controller-busy window ended -> enact the pending defrag plan
            if self.allocator == "monkeytree" and self.pendingDefrag is not None \
                    and self._clock >= self.controllerBusyUntil - 1e-9:
                self._mtree_enact()

            # 2. Enqueue new jobs
            newJobs = self.tracer.issue(self._clock)
            if len(newJobs) > 0:
                simLogger.debug(f"[{self._clock}] New jobs: {newJobs}")
                flagNewJob = True
                for job in newJobs:
                    job.set_queue_length(len(self.pendingJobs))
                    self.pendingJobs.append(job)
                    if not self.enableLazyProfiling:
                        profilingOverhead += self.ckpt_overhead(job)

            # 3. Schedule pending jobs. A post-window repair is an admission barrier;
            # arrivals still queue while running jobs continue to release capacity.
            jobToUpdate = self._allocate_pending_jobs(flagNewJob)

            # 4. Update job state
            for job in jobToUpdate:
                simLogger.debug(f"[{self._clock}] Scheduling {job}")
                self.pendingJobs.remove(job)
                # Update job state
                if job.get_status() == "pending":
                    job.set_start_time(self._clock)
                job.set_status("running")
                job.placementScore = self._placement_score(job)   # record placement quality
                # ILP rescheduler: uniform first step already done (min-score placement);
                # cache a closed repair plan and schedule the activation wakeup
                if self.allocator == "rescheduler" and job.placementScore > 0:
                    self._on_contended_placement(job)
                elif self.allocator == "scoring" and job.placementScore > 0:
                    # Observation only: the scoring arm never reschedules, but tracking its
                    # contended arrivals gives the r=0 point of the multiplier curve. The
                    # wakeup mirrors the rescheduler's activation gate so that comm-light
                    # jobs are classified at the same point in their lifetime.
                    self._track_contended(job, self._overlap_component(job))
                    self.pendingActivations.append(
                        (self._clock + self.activationWindow, job,
                         getattr(job, "placementVersion", 0)))
                if self.networkModel == "coarse":
                    updatedJobs, contentNum = self.update_speed_on_join(job)
                    if self.logStage:
                        job.stageStartTime = self._clock
                        job.stageContentJobs = self.get_all_contented_jobs(job)
                        job.stageSpeed = job.get_speed()

            # Flow model: recompute all running-job speeds once per placement change this tick.
            if self.networkModel == "flow" and (jobToUpdate or jobToRemove):
                self.refresh_network()

            # MonkeyTree controller: fragmentation check after this event's placements
            if self.allocator == "monkeytree" and jobToUpdate:
                self._mtree_check()

            # cluster-state time series (busyness): post-scheduling state at this event time;
            # same-instant iterations overwrite so each clock value appears once
            state = (round(self._clock, 1), len(self.pendingJobs),
                     sum(j.numGpus for j in self.pendingJobs), len(self.runningJobs),
                     sum(j.numGpus for j in self.runningJobs.values()))
            if self.clusterStateLog and self.clusterStateLog[-1][0] == state[0]:
                self.clusterStateLog[-1] = state
            else:
                self.clusterStateLog.append(state)

            # 5. Heartbeat: the event-driven clock jumps, so fire on each crossed
            #    clockInterval boundary (the old `% == 0` almost never hits a float clock)
            if self._clock // self.clockInterval > getattr(self, "_lastBeat", -1):
                self._lastBeat = self._clock // self.clockInterval
                simLogger.info(f"[{self._clock:.0f}] Running: {len(self.runningJobs)} "
                               f"({sum(j.numGpus for j in self.runningJobs.values())} GPUs) | "
                               f"Pending: {len(self.pendingJobs)} | Finished: {count}/{self.jobNum}")
        simLogger.info(f"Finished {self.jobNum} jobs within {self._clock} seconds!")
        if self.allocator in ("rescheduler", "monkeytree"):
            simLogger.info(f"{self.allocator}: {self.ilpSolveCount} ILP solves "
                           f"({getattr(self, 'ilpSolveTime', 0.0):.1f}s total, max |J|={getattr(self, 'ilpMaxJ', 0)}), "
                           f"{self.migrationCount} migrations")
            for (method, status), (cnt, tsum) in sorted(getattr(self, "ilpMethodStats", {}).items()):
                simLogger.info(f"  solve path {method}/{status}: {cnt} calls, {tsum:.1f}s")
            if getattr(self, "ilpSolveLog", None):
                solveDf = pd.DataFrame(self.ilpSolveLog, columns=[
                    "clock", "jobId", "trigger", "method", "status", "solveTime",
                    "numJobs", "numNodes", "sumDemand", "maxDemand",
                    "racksWithCap", "quietRacks", "background"])
                solveDf.to_csv(f"{self.logDir}/ilp_solves_{self.logFileName}.csv", index=False)
                simLogger.info(f"ILP solve log saved to {self.logDir}/ilp_solves_{self.logFileName}.csv")
            if self.migrationLog:
                migDf = pd.DataFrame(self.migrationLog, columns=[
                    "clock", "jobId", "numGpus", "remainAtMigration", "charge"])
                migDf.to_csv(f"{self.logDir}/migrations_{self.logFileName}.csv", index=False)
        # Tracking is a requested output contract: emit a header-only file when no
        # job arrived contended so callers can distinguish "zero events" from a
        # failed or incomplete run. The scoring arm tracks but never repairs, which
        # gives the r=0 point of the multiplier curve.
        if self.resolutionTrack or self.trackSolvableTime:
            # per contended-at-arrival job: true resolution clock, plus first
            # clean-plan clock when --track-solvable-time is enabled.
            columns = ["jobId", "contendedClock", "score", "j0"]
            if self.trackSolvableTime:
                columns += ["solvabilityPolicyVersion", "solvableClock", "solvableType"]
            columns += ["resolveClock", "resolveType"]
            resDf = pd.DataFrame(
                [{"jobId": jid, **rec} for jid, rec in self.resolutionTrack.items()],
                columns=columns)
            resDf.to_csv(f"{self.logDir}/resolution_{self.logFileName}.csv", index=False)
            simLogger.info(f"Resolution log saved to {self.logDir}/resolution_{self.logFileName}.csv")
        if self.clusterStateLog:
            stateDf = pd.DataFrame(self.clusterStateLog, columns=[
                "clock", "pendingJobs", "pendingGpus", "runningJobs", "usedGpus"])
            stateDf.to_csv(f"{self.logDir}/cluster_state_{self.logFileName}.csv", index=False)
            simLogger.info(f"Cluster-state series saved to {self.logDir}/cluster_state_{self.logFileName}.csv")
        if not self.enableLazyProfiling:
            simLogger.info(f"Profiling Overhead: {profilingOverhead}")
        self.log_job_state_summary()
        if self.logStage:
            self.save_job_stages_json()
            self.save_contention_group_json()
        shutil.rmtree(self.tmpPath)


def main():
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Cluster Simulation")
    
    # Trace related arguments
    parser.add_argument("--trace", type=str, default="lucid__dp_3d_ep", choices=TRACER.keys(),
                      help="Trace type to use")
    parser.add_argument("--total-jobs", type=int, default=0,
                      help="Total number of jobs to simulate (0 for all)")
    parser.add_argument("--trace-round", type=int, default=1,
                      help="Number of rounds to simulate")
    parser.add_argument("--seed", type=int, default=1234,
                      help="Random seed (used by stochastic experiment arms)")
    # Topology related arguments
    parser.add_argument("--topo", type=str, default="lucid",
                      choices=["crux-single", "meta", "lucid"],
                      help="Topology type to use")
    # Scheduler related arguments
    parser.add_argument("--scheduler", type=str, default="fifo",
                      choices=["fifo", "sjf", "tiresias", "lucid"],
                      help="Scheduling policy to use")
    # Allocator related arguments
    parser.add_argument("--allocator", type=str, default="rescheduler",
                      choices=ALLOCATORS,
                      help="Resource allocation strategy to use")

    # Logging related arguments
    parser.add_argument("--log-dir", type=str, default="./log",
                      help="Directory to store simulation logs")

    # Crux related arguments
    parser.add_argument("--enable-crux", action="store_true",
                      help="Enable Crux")
    parser.add_argument("--log-stage", action="store_true",
                      help="Log stage")

    # Adaptive threshold
    parser.add_argument("--adaptive-threshold", type=int, default=500,
                      help="Adaptive threshold for rescheduler")

    # Rescheduler related arguments
    parser.add_argument("--ckpt-overhead", action="store_true", default=False,
                      help="Enable ckpt overhead profiling")
    parser.add_argument("--ckpt-alpha", type=float, default=30,
                      help="Migration overhead alpha (fixed). "
                           "Blocking: 60, Overlapped: 30, Serving: 30")
    parser.add_argument("--ckpt-beta", type=float, default=0,
                      help="Migration overhead beta (per-node scaling). "
                           "Blocking: 10, Overlapped: 0")

    # Set the ratio for rescheduling, used for showing multiplier feature of rescheduler
    parser.add_argument("--reschedule-ratio", type=float, default=1.0,
                      help="Reschedule ratio for rescheduler")

    # Rescheduler+
    parser.add_argument("--rescheduler-plus", action="store_true", default=False,
                      help="Enable rescheduler+")
    # Flow-level network model
    parser.add_argument("--network-model", type=str, default="flow", choices=["coarse", "flow"],
                      help="Contention model: flow (inter-job flow-level, used for all reported "
                           "results) or coarse (logistic; note ecmp_collision draws from the "
                           "global RNG, so coarse runs are not reproducible)")
    parser.add_argument("--routing", type=str, default="ecmp",
                      choices=["spray", "ecmp", "perfect", "crux", "monkeytree", "partition"],
                      help="Routing scheme (flow model only); ecmp is stock hardware behaviour "
                           "and the default for reported results. perfect (= monkeytree) is the "
                           "idealized collision-free upper bound, not a deployable scheme")
    parser.add_argument("--oversub", type=float, default=4,
                      help="End-to-end oversubscription ratio (flow model): a GPU's bandwidth to "
                           "the far side of the fabric relative to its local bandwidth. Split "
                           "evenly over the fabric's uplink-bearing tiers as r = oversub**(1/T), "
                           "so each tier is narrower than the one below and the same setting "
                           "means the same thing on fabrics of different depth")
    parser.add_argument("--load", type=float, default=1.0,
                      help="Load knob: compress arrivals (submitTime /= load) to raise concurrency")
    parser.add_argument("--save-graphs", action="store_true", default=False,
                      help="Save contention graphs (debug; slows the coarse model heavily)")
    parser.add_argument("--activation-window", type=float, default=300,
                      help="Rescheduler: observation window (s) before a contended job may migrate")
    parser.add_argument("--migration-overhead", type=float, default=10,
                      help="Rescheduler: blocking time (s) charged per migrated job (overlapped migration)")
    parser.add_argument("--defrag-time-limit", type=float, default=5,
                      help="MonkeyTree: solver cap (s); solve time is simulated controller-busy time")
    parser.add_argument("--migration-overhead-model", type=str, default="flat", choices=["flat", "scaled"],
                      help="flat: 10s for everyone (their assumption); scaled: baseline pays "
                           "size-dependent NCCL re-init (6.05 + 2.97*gpus/32), ours keeps flat")
    parser.add_argument("--track-solvable-time", action="store_true", default=False,
                      help="Rescheduler diagnostic: log first time a clean reschedule plan exists")
    args = parser.parse_args()

    # Create log directory if it doesn't exist
    if not os.path.exists(args.log_dir):
        os.makedirs(args.log_dir)

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Initialize tracer
    tracer = Tracer(args.trace, args.total_jobs, args.trace_round, args.load)
    if tracer.empty():
        print(f"[ERROR] No jobs found in the trace")
        return

    # Validate ckpt_alpha and ckpt_beta, reschedule_ratio
    if args.ckpt_alpha < 0 or args.ckpt_beta < 0:
        print(f"[ERROR] ckpt_alpha and ckpt_beta must be non-negative")
        return
    if args.reschedule_ratio < 0 or args.reschedule_ratio > 1:
        print(f"[ERROR] reschedule_ratio must be between 0 and 1")
        return
    if args.allocator == "rescheduler" and args.reschedule_ratio != 1.0:
        print(f"[WARNING] Setting reschedule_ratio to {args.reschedule_ratio} for rescheduler")

    # Initialize simulator
    simulator = Simulator(tracer,
                        args.topo,
                        args.scheduler,
                        args.allocator,
                        args.log_dir,
                        "DEBUG",
                        args.enable_crux,
                        args.log_stage, 
                        args.adaptive_threshold, 
                        args.ckpt_overhead, 
                        args.ckpt_alpha, 
                        args.ckpt_beta,
                        args.reschedule_ratio,
                        args.rescheduler_plus,
                        args.network_model,
                        args.routing,
                        args.oversub,
                        args.save_graphs,
                        args.activation_window,
                        args.migration_overhead,
                        args.defrag_time_limit,
                        args.migration_overhead_model,
                        args.track_solvable_time)

    simulator.run()


if __name__ == "__main__":
    main()
