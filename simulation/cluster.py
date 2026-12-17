from functools import partial
from topo import Topology, Node, reserve_multi_node_allocation
from utils import simLogger
from job import Job


ALLOCATORS = ["consolidation", "scoring", "rescheduler", "monkeytree"]


class Cluster:
    def __init__(self, topo: Topology, allocatorName="rescheduler"):
        assert isinstance(topo, Topology)
        self.topo = topo
        self.allocatorName = allocatorName
        self.allocator = self._get_allocator(allocatorName)
        simLogger.info(f"Cluster initialized with allocator: {allocatorName}")

    def _get_allocator(self, allocator: str):
        if allocator not in ALLOCATORS:
            raise ValueError(f"Invalid allocator: {allocator}")
        if allocator in ("scoring", "rescheduler"):
            return partial(self.allocate_gpus_scoring, nodeLevel=True)
        # MonkeyTree applies its defragmentation controller after consolidation.
        return partial(self.allocate_gpus_consolidation, nodeLevel=True)

    def available_gpus(self, nodeLevel=False):
        return self.topo.available_gpus(nodeLevel)
    
    def available_nodes(self):
        return self.topo.available_nodes()
    
    def total_gpus(self):
        return self.topo.total_gpus()

    def reserved_gpu_demand(self, job: Job):
        """Schedulable capacity consumed under selective whole-node reservation."""
        perNode = self.topo.maxGpusPerNode
        if job.numGpus <= perNode:
            return job.numGpus
        return -(-job.numGpus // perNode) * perNode

    # Job allocation
    def allocate_gpus(self, job: Job, allJobs: dict[str, Job]):
        """
        Allocate GPUs for a job.
        Args:
            jobId: The ID of the job.
            numGpus: The number of GPUs to allocate.
            allJobs: The list of all jobs in the cluster. This is only used for contention-aware allocation.
        Returns:
            A dictionary of allocated GPUs.
            The key is the node, and the value is a list of GPUs allocated to the node.
            If the allocation fails, return None.
        """
        self.curRunningJobs = allJobs # Update the list of all running jobs in the cluster.
        self.curJob = job # Update the current job.
        self.curJobId = job.jobId # Update the current job ID.
        self.curJobNumGpus = job.numGpus # Update the current job number of GPUs.

        assert job.jobId not in self.topo.jobs
        assert job.numGpus > 0

        # Sub-node jobs can use shared capacity.  Jobs that need at least one
        # full node must see only empty-node capacity; multi-node allocations
        # are reserved below after their actual GPU IDs have been assigned.
        wholeNodePlacement = job.numGpus >= self.topo.maxGpusPerNode
        totalGpus = self.available_gpus(nodeLevel=wholeNodePlacement)

        if job.numGpus > totalGpus:
            return None

        allocatedGpus = self.allocator()
        if allocatedGpus is None:
            simLogger.error(f"Failed to allocate GPUs for job {job} with {totalGpus} GPUs available")
            return None

        if not reserve_multi_node_allocation(job.jobId, allocatedGpus):
            for node in allocatedGpus:
                node.release_gpus(job.jobId)
            simLogger.error(f"Multi-node allocation for {job} included a shared node")
            return None

        return allocatedGpus

    # Intuitive-consolidation allocation based on CRUX paper
    def allocate_gpus_consolidation(self, nodeLevel: bool):
        allocatedGpus = None
        if self.curJobNumGpus <= self.topo.maxGpusPerNode:
            allocatedGpus = self.allocate_gpus_within_node()

        if allocatedGpus is None and self.curJobNumGpus <= self.topo.maxGpusPerRack:
            allocatedGpus = self.allocate_gpus_within_rack(nodeLevel=nodeLevel)

        if allocatedGpus is None:
            numGpus = self.curJobNumGpus
            allocatedGpus = {}
            self.topo.racks.sort(key=lambda x: x.available_gpus(nodeLevel=nodeLevel), reverse=True)
            for rack in self.topo.racks:
                numToAllocate = min(rack.available_gpus(nodeLevel=nodeLevel), numGpus)
                _allocatedGpus = rack.allocate_gpus(self.curJobId, numToAllocate, nodeLevel)
                if _allocatedGpus is not None:
                    allocatedGpus.update(_allocatedGpus)
                    numGpus -= numToAllocate
                    if numGpus == 0:
                        break
            if numGpus > 0:
                # rollback
                for node in allocatedGpus.keys():
                    node.release_gpus(self.curJobId)
                allocatedGpus = None
        return allocatedGpus

    def _effective_node_capacity(self, node, reclaimJob=None, nodeLevel=True):
        """Available capacity in a read-only placement snapshot.

        A retry plans as if ``reclaimJob`` released its current allocation. At node
        granularity, a node is usable only when no other job would remain on it.
        """
        if reclaimJob is not None and node.reservedBy == reclaimJob.jobId:
            return node.total_gpus()
        if node.reservedBy is not None:
            return 0
        reclaimed = 0
        if reclaimJob is not None:
            reclaimed = sum(1 for owner in node.gpuToJobDict.values()
                            if owner == reclaimJob.jobId)
        available = node.available_gpus() + reclaimed
        if nodeLevel:
            return available if available == node.total_gpus() else 0
        return available

    def _effective_crossing_count(self, domain, levelAttr, reclaimJob=None):
        """Crossing count after removing ``reclaimJob`` from its current placement."""
        count = domain.crossingCount
        if reclaimJob is not None:
            occupied = getattr(reclaimJob, levelAttr)
            if len(occupied) > 1 and domain in occupied:
                count -= 1
        assert count >= 0, f"negative effective crossing count on {domain.name}"
        return count

    def _plan_on_racks(self, racks, numGpus, reclaimJob=None):
        """Build a node/count plan from an ordered rack list without allocating it."""
        plan = {}
        remaining = numGpus
        for rack in racks:
            nodes = sorted(rack.nodes,
                           key=lambda n: self._effective_node_capacity(
                               n, reclaimJob, nodeLevel=True),
                           reverse=True)
            for node in nodes:
                capacity = self._effective_node_capacity(node, reclaimJob, nodeLevel=True)
                if capacity <= 0:
                    continue
                take = min(capacity, remaining)
                plan[node] = take
                remaining -= take
                if remaining == 0:
                    return plan
        return None

    def _plan_gpus_scoring(self, job, reclaimJob=None, cleanOnly=False):
        """Pure implementation of the scoring allocator.

        Returns ``(node_gpu_counts, score)`` without changing allocations, topology
        membership, crossing counters, or the ordering of topology collections.
        Both modes stop at the enclosing level; the level is never raised to buy a
        lower score, since a larger uplink set costs future arrivals their disjoint
        options. ``cleanOnly`` only narrows the result: it returns a placement at
        that level when the score is zero and ``None`` otherwise, so a caller
        looking for a disjoint move gets one only if it exists without climbing.
        """
        numGpus = job.numGpus
        nodeCapacity = lambda n, nodeLevel=True: self._effective_node_capacity(
            n, reclaimJob, nodeLevel)
        rackCapacity = lambda r: sum(nodeCapacity(n) for n in r.nodes)

        # Match allocate_gpus(): scoring uses whole-node capacity at cluster level.
        if numGpus > sum(nodeCapacity(n) for n in self.topo.nodes):
            return None

        if numGpus <= self.topo.maxGpusPerNode:
            for node in sorted(self.topo.nodes, key=lambda n: nodeCapacity(n, False)):
                if nodeCapacity(node, False) >= numGpus:
                    return {node: numGpus}, 0

        if numGpus <= self.topo.maxGpusPerRack:
            candidates = []
            for rack in self.topo.racks:
                if rackCapacity(rack) < numGpus:
                    continue
                remaining = numGpus
                usedNodes = 0
                for node in sorted(rack.nodes, key=nodeCapacity, reverse=True):
                    remaining -= min(nodeCapacity(node), remaining)
                    usedNodes += 1
                    if remaining == 0:
                        break
                candidates.append((usedNodes, rackCapacity(rack), rack))
            if candidates:
                _, _, rack = min(candidates, key=lambda item: (item[0], item[1]))
                return self._plan_on_racks([rack], numGpus, reclaimJob), 0

        rackScore = lambda rack: self._effective_crossing_count(
            rack, "racks", reclaimJob)
        podScore = lambda pod: self._effective_crossing_count(
            pod, "pods", reclaimJob)
        superpodScore = lambda superpod: self._effective_crossing_count(
            superpod, "superpods", reclaimJob)

        # Each entry is one possible enclosing level and its candidate domains.
        levels = [
            (self.topo.pods, lambda pod: pod.racks,
             lambda rack: [rackScore(rack)]),
            (self.topo.superpods, lambda superpod: superpod.racks,
             lambda rack: [podScore(rack.parent), rackScore(rack)]),
            ([self.topo], lambda topo: topo.racks,
             lambda rack: [superpodScore(rack.parent.parent),
                           podScore(rack.parent), rackScore(rack)]),
        ]
        for domains, domainRacks, scoreParts in levels:
            candidates = []
            for domain in domains:
                orderedRacks = sorted(
                    domainRacks(domain),
                    key=lambda rack: (sum(scoreParts(rack)), -rackCapacity(rack)))
                selected = []
                remaining = numGpus
                for rack in orderedRacks:
                    capacity = rackCapacity(rack)
                    if capacity <= 0:
                        continue
                    selected.append(rack)
                    remaining -= min(capacity, remaining)
                    if remaining == 0:
                        break
                if remaining == 0:
                    plan = self._plan_on_racks(selected, numGpus, reclaimJob)
                    assert plan is not None
                    # Alg. 1 sums E_n(lambda) over selected nodes. Nodes in one
                    # rack share the same ancestor-domain counters, but each node
                    # contributes them independently to the placement score.
                    contention = [count for node in plan
                                  for count in scoreParts(node.parent)]
                    score = sum(contention)
                    candidates.append((score, len(selected), plan))
            if candidates:
                score, _, plan = min(candidates, key=lambda item: (item[0], item[1]))
                if cleanOnly and score != 0:
                    return None          # do not climb; the enclosing level is final
                return plan, score
        return None

    def preview_scoring_placement(self, job):
        """Return ``(candidate_nodes, score)`` for a running job without mutating state.

        The preview treats the job's current allocation as reusable, which is the
        resource view needed by activation- and release-triggered direct moves.
        """
        result = self._plan_gpus_scoring(job, reclaimJob=job)
        if result is None:
            return None
        plan, score = result
        return tuple(plan), score

    def preview_disjoint_placement(self, job):
        """Return an arrival-only zero-score placement from a read-only snapshot."""
        result = self._plan_gpus_scoring(job, reclaimJob=job, cleanOnly=True)
        if result is None:
            return None
        plan, score = result
        assert score == 0
        return tuple(plan)

    def allocate_gpus_scoring(self, nodeLevel: bool):
        """Placement by uplink-set scoring (Alg. 1 in the paper)."""
        assert nodeLevel, "the scoring allocator operates at whole-node granularity"
        result = self._plan_gpus_scoring(self.curJob)
        if result is None:
            return None
        plan, score = result
        allocatedGpus = {}
        for node, count in plan.items():
            allocated = node.allocate_gpus(self.curJobId, count)
            if allocated is None:
                for allocatedNode in allocatedGpus:
                    allocatedNode.release_gpus(self.curJobId)
                return None
            allocatedGpus.update(allocated)
        simLogger.debug(f"scoring allocation = {score} of job {self.curJob}")
        return allocatedGpus

    def allocate_gpus_within_rack(self, nodeLevel: bool):
        candidates = []
        for rack in self.topo.racks:
            if rack.available_gpus(nodeLevel=nodeLevel) >= self.curJobNumGpus:
                candidates.append(rack)
        
        if len(candidates) == 0:
            return None

        # Choose the best-fit rack, in other words, the least amount of nodes used
        usedNodes = {}
        for rack in candidates:
            numNodes = 0
            _numGpus = self.curJobNumGpus
            # sort nodes by available_gpus, the order of nodes in rack does not matter.
            rack.nodes.sort(key=lambda x: x.available_gpus(nodeLevel=nodeLevel), reverse=True)
            # allocate gpus to the nodes
            for node in rack.nodes:
                _numGpus -= node.available_gpus(nodeLevel=nodeLevel)
                numNodes += 1
                if _numGpus <= 0:
                    break
            usedNodes[rack] = numNodes

        # Choose the rack with the least amount of nodes used;
        # break ties by fewest free GPUs (best-fit, as in Slurm-like consolidation)
        bestRack = min(usedNodes, key=lambda r: (usedNodes[r], r.available_gpus(nodeLevel=nodeLevel)))
        allocatedGpus = bestRack.allocate_gpus(self.curJobId, self.curJobNumGpus, nodeLevel)
        if allocatedGpus is not None:
            return allocatedGpus
        return None

    def allocate_gpus_within_node(self):
        self.topo.nodes.sort(key=lambda x: x.available_gpus(), reverse=False)
        for node in self.topo.nodes:
            allocatedGpus = node.allocate_gpus(self.curJobId, self.curJobNumGpus)
            if allocatedGpus is not None:
                return allocatedGpus
        return None
