import json
import random
from typing import Dict, List
from utils import simLogger


class Node:
    def __init__(self, parent, nodeName, numGpus, numCpus, upBW = 0, peerBW = 0, upLatency = 0, peerLatency = 0):
        self.parent = parent
        self.name = nodeName
        self.numGpus = numGpus
        self.numCpus = numCpus
        self.upBW = upBW
        self.peerBW = peerBW
        self.upLatency = upLatency
        self.peerLatency = peerLatency
        self.gpuToJobDict = {i: None for i in range(self.numGpus)}
        # A multi-node job reserves every node in its placement, including the
        # unused GPUs on its final node.  Single-node jobs leave this unset and
        # may continue to share the node at GPU granularity.
        self.reservedBy = None

    ############################################################
    # New methods Start
    ############################################################
    def __str__(self):
        return self.name

    def total_gpus(self):
        return self.numGpus

    @property
    def jobs(self):
        owners = {job for job in self.gpuToJobDict.values() if job is not None}
        if self.reservedBy is not None:
            owners.add(self.reservedBy)
        return owners

    def available_gpus(self, nodeLevel=False):
        """
        Return the number of available GPUs on the node.
        If nodeLevel is True, return the number of available GPUs on empty nodes.
        """
        if self.reservedBy is not None:
            return 0
        num_available_gpus = 0
        for i in range(self.numGpus):
            if self.gpuToJobDict[i] is None:
                num_available_gpus += 1
        if nodeLevel:
            return num_available_gpus if num_available_gpus == self.numGpus else 0
        else:
            return num_available_gpus

    def free(self):
        return self.available_gpus() == self.numGpus

    def can_reserve(self, jobId):
        """Whether ``jobId`` can exclusively reserve this node."""
        return (self.reservedBy in (None, jobId)
                and self.jobs == {jobId})

    def reserve(self, jobId):
        """Hide this node's unused GPUs from every later allocation."""
        if not self.can_reserve(jobId):
            return False
        self.reservedBy = jobId
        return True

    def allocate_gpus(self, jobId, requestedGpus) -> dict:
        """
        This function does not consider the node level.
        The node level should be considered in the higher level.
        """
        if requestedGpus > self.available_gpus() or requestedGpus <= 0  :
            return None
        else:
            allocatedGpus = []
            for i in range(self.numGpus):
                if self.gpuToJobDict[i] is None:
                    self.gpuToJobDict[i] = jobId
                    requestedGpus -= 1
                    allocatedGpus.append(i)
                if requestedGpus == 0:
                    break
            assert requestedGpus == 0, f"Requested GPUs: {requestedGpus}, Available GPUs: {self.available_gpus()}"
            self.parent.add_job(jobId)
            return {self: allocatedGpus}

    def release_gpus(self, jobId):
        for i in range(self.numGpus):
            if self.gpuToJobDict[i] == jobId:
                self.gpuToJobDict[i] = None
        if self.reservedBy == jobId:
            self.reservedBy = None
        self.parent.release_gpus(jobId)

    ############################################################
    # New methods End
    ############################################################


def reserve_multi_node_allocation(jobId, allocation):
    """Reserve every node iff an allocation spans multiple nodes.

    The GPU lists in ``allocation`` remain unchanged, so workload and network
    models still observe the job's actual GPU count rather than reserved slack.
    """
    nodes = tuple(allocation)
    if len(nodes) <= 1:
        return True
    if not all(node.can_reserve(jobId) for node in nodes):
        return False
    for node in nodes:
        assert node.reserve(jobId)
    return True


class Rack:
    def __init__(self, parent, name: str, upBW: int, peerBW: int, upLatency: int, peerLatency: int, topo: Dict):
        self.parent = parent
        self.name = name
        self.upBW = upBW
        self.peerBW = peerBW
        self.upLatency = upLatency
        self.peerLatency = peerLatency
        self.nodes = []
        self.jobs = []
        self.crossingCount = 0  # multi-domain jobs crossing this rack (incremental score e_i^1)
        self.flowCrossingCount = 0  # same, weighted by each job's num_flows (MonkeyTree frag degree)
        for n in topo:
            # To be compatible with the old topo format
            node = Node(self, n["name"], n["gpuNum"], 2 * n["gpuNum"], upBW, peerBW, upLatency, peerLatency)
            self.nodes.append(node)

    def __str__(self):
        return self.name

    def add_job(self, jobId):
        if jobId not in self.jobs:
            self.jobs.append(jobId)
            self.parent.add_job(jobId)

    def remove_job(self, jobId):
        if jobId in self.jobs:
            self.jobs.remove(jobId)

    # This function is called from higher level to lower level
    def allocate_gpus(self, jobId, num_gpus: int, nodeLevel: bool) -> dict:
        self.nodes.sort(key=lambda x: x.available_gpus(nodeLevel), reverse=True)
        allAllocatedGpus = {}
        for node in self.nodes:
            gpu_to_allocate = min(node.available_gpus(nodeLevel), num_gpus)
            allocatedGpus = node.allocate_gpus(jobId, gpu_to_allocate)
            if allocatedGpus is None:
                continue
            allAllocatedGpus.update(allocatedGpus)
            num_gpus -= gpu_to_allocate
            if num_gpus == 0:
                self.add_job(jobId)
                return allAllocatedGpus
        # rollback
        for node in allAllocatedGpus.keys():
            node.release_gpus(jobId)
        return None

    # This function is called from lower level to higher level
    def release_gpus(self, jobId):
        self.remove_job(jobId)
        self.parent.release_gpus(jobId)

    def available_gpus(self, nodeLevel=False) -> int:
        return sum(node.available_gpus(nodeLevel) for node in self.nodes)

    def total_gpus(self) -> int:
        return sum(node.total_gpus() for node in self.nodes)
    

class Pod:
    def __init__(self, parent, name: str, upBW: int, peerBW: int, upLatency: int, peerLatency: int, topo: List[Dict]):
        self.parent = parent
        self.name = name
        self.upBW = upBW
        self.peerBW = peerBW
        self.upLatency = upLatency
        self.peerLatency = peerLatency
        self.racks = []
        self.nodes = []
        self.jobs = []
        self.crossingCount = 0  # multi-domain jobs crossing this pod (incremental score e_i^2)
        self.flowCrossingCount = 0  # same, weighted by num_flows
        for r in topo:
            rack = Rack(self, r["name"], r["upBW"], r["peerBW"], r["upLatency"], r["peerLatency"], r["child"])
            self.racks.append(rack)
            self.nodes.extend(rack.nodes)

    def __str__(self):
        return self.name

    def add_job(self, jobId):
        if jobId not in self.jobs:
            self.jobs.append(jobId)
            self.parent.add_job(jobId)

    def remove_job(self, jobId):
        if jobId in self.jobs:
            self.jobs.remove(jobId)

    def allocate_gpus(self, jobId, num_gpus: int, nodeLevel: bool) -> dict:
        self.racks.sort(key=lambda x: x.available_gpus(nodeLevel), reverse=True)
        allAllocatedGpus = {}
        for rack in self.racks:
            gpu_to_allocate = min(rack.available_gpus(nodeLevel), num_gpus)
            allocatedGpus = rack.allocate_gpus(jobId, gpu_to_allocate, nodeLevel)
            if allocatedGpus is None:
                continue
            allAllocatedGpus.update(allocatedGpus)
            num_gpus -= gpu_to_allocate
            if num_gpus == 0:
                self.add_job(jobId)
                return allAllocatedGpus
        # rollback
        for node in allAllocatedGpus.keys():
            node.release_gpus(jobId)
        return None

    def release_gpus(self, jobId):
        self.remove_job(jobId)
        self.parent.release_gpus(jobId)

    def available_gpus(self, nodeLevel=False) -> int:
        return sum(rack.available_gpus(nodeLevel) for rack in self.racks)

    def total_gpus(self) -> int:
        return sum(rack.total_gpus() for rack in self.racks)


class Superpod:
    def __init__(self, parent, name: str, upBW: int, peerBW: int, upLatency: int, peerLatency: int, topo: List[Dict]):
        self.parent = parent
        self.name = name
        self.upBW = upBW
        self.peerBW = peerBW
        self.upLatency = upLatency
        self.peerLatency = peerLatency
        self.pods = []
        self.racks = []
        self.nodes = []
        self.jobs = []
        self.crossingCount = 0  # multi-domain jobs crossing this superpod
        self.flowCrossingCount = 0  # same, weighted by num_flows

        for p in topo:
            pod = Pod(self, p["name"], p["upBW"], p["peerBW"], p["upLatency"], p["peerLatency"], p["child"])
            self.pods.append(pod)
            self.racks.extend(pod.racks)
            self.nodes.extend(pod.nodes)

    def __str__(self):
        return self.name
    
    def add_job(self, jobId):
        if jobId not in self.jobs:
            self.jobs.append(jobId)
            self.parent.add_job(jobId)

    def remove_job(self, jobId):
        if jobId in self.jobs:
            self.jobs.remove(jobId)
    
    def allocate_gpus(self, jobId, num_gpus: int, nodeLevel: bool) -> dict:
        self.pods.sort(key=lambda x: x.available_gpus(nodeLevel), reverse=True)
        allAllocatedGpus = {}
        for pod in self.pods:
            gpu_to_allocate = min(pod.available_gpus(nodeLevel), num_gpus)
            allocatedGpus = pod.allocate_gpus(jobId, gpu_to_allocate, nodeLevel)
            if allocatedGpus is None:
                continue
            allAllocatedGpus.update(allocatedGpus)
            num_gpus -= gpu_to_allocate
            if num_gpus == 0:
                self.add_job(jobId)
                return allAllocatedGpus
        # rollback
        for node in allAllocatedGpus.keys():
            node.release_gpus(jobId)
        return None
    
    def release_gpus(self, jobId):
        self.remove_job(jobId)
        self.parent.release_gpus(jobId)

    def available_gpus(self, nodeLevel=False) -> int:
        return sum(pod.available_gpus(nodeLevel) for pod in self.pods)

    def total_gpus(self) -> int:
        return sum(pod.total_gpus() for pod in self.pods)


class Topology:
    """
    The topology should be created from a list of dicts and never modified.
    """
    def __init__(self, topo: Dict, ecmp_ratio: float = 0.5):
        self.parent = None # For compatibility with other classes
        self.jobs: list[str] = []
        self.superpods: list[Superpod] = []
        self.pods: list[Pod] = []
        self.racks: list[Rack] = []
        self.nodes: list[Node] = []
        self.ecmp_ratio = ecmp_ratio

        # Add all superpods, pods, racks and nodes to the topology
        for s in topo:
            superpod = Superpod(self, s["name"], s["upBW"], s["peerBW"], s["upLatency"], s["peerLatency"], s["child"])
            self.superpods.append(superpod)
            self.pods.extend(superpod.pods)
            self.racks.extend(superpod.racks)
            self.nodes.extend(superpod.nodes)

        self.totalGpus = sum(superpod.total_gpus() for superpod in self.superpods)

        # Used for best-consolidation allocation
        self.maxGpusPerNode = max(node.total_gpus() for node in self.nodes)
        self.maxGpusPerRack = max(rack.total_gpus() for rack in self.racks)
        self.maxGpusPerPod = max(pod.total_gpus() for pod in self.pods)
        self.maxGpusPerSuperpod = max(superpod.total_gpus() for superpod in self.superpods)

        simLogger.info(f"Topology created: {str(self)}")
        simLogger.info(f"Total GPUs: {self.totalGpus}")
        simLogger.info(f"Max GPUs per node: {self.maxGpusPerNode}")
        simLogger.info(f"Max GPUs per rack: {self.maxGpusPerRack}")
        simLogger.info(f"Max GPUs per pod: {self.maxGpusPerPod}")
        simLogger.info(f"Max GPUs per superpod: {self.maxGpusPerSuperpod}")


    def __str__(self):
        return f"TOPO(S{len(self.superpods)}-P{len(self.pods)}-R{len(self.racks)}-N{len(self.nodes)}-G{self.available_gpus()})"

    def available_gpus(self, nodeLevel=False) -> int:
        return sum(superpod.available_gpus(nodeLevel) for superpod in self.superpods)
    
    def available_nodes(self) -> list[Node]:
        return [node for node in self.nodes if node.free()]
    
    def total_gpus(self) -> int:
        return sum(superpod.total_gpus() for superpod in self.superpods)
    
    def add_job(self, jobId):
        if jobId not in self.jobs:
            self.jobs.append(jobId)

    def release_gpus(self, jobId):
        if jobId in self.jobs:
            self.jobs.remove(jobId)

    def ecmp_collision(self):
        return random.random() < self.ecmp_ratio

    @staticmethod
    def check_valid_topo(topo: List[Dict]) -> bool:
        assert isinstance(topo, list)

        superpodSet = set()
        podSet = set()
        rackSet = set()
        nodeSet = set()

        # check superpods
        for superpod in topo:
            assert isinstance(superpod, dict)
            assert superpod["name"] not in superpodSet
            superpodSet.add(superpod["name"])
            # check pods
            assert "child" in superpod
            assert isinstance(superpod["child"], list)
            for pod in superpod["child"]:
                assert isinstance(pod, dict)
                assert pod["name"] not in podSet
                podSet.add(pod["name"])
                # check racks
                assert "child" in pod
                assert isinstance(pod["child"], list)
                for rack in pod["child"]:
                    assert isinstance(rack, dict)
                    assert rack["name"] not in rackSet
                    rackSet.add(rack["name"])
                    # check nodes
                    assert "child" in rack
                    assert isinstance(rack["child"], list)
                    for node in rack["child"]:
                        assert isinstance(node, dict)
                        assert node["name"] not in nodeSet
                        nodeSet.add(node["name"])

        return
    
    @staticmethod
    def create_from_dict(topo: Dict, ecmp_ratio: float = 0.5) -> 'Topology':
        Topology.check_valid_topo(topo)
        return Topology(topo, ecmp_ratio)

    @staticmethod
    def create_from_json(json_path: str, ecmp_ratio: float = 0.5) -> 'Topology':
        with open(json_path, 'r') as f:
            topo = json.load(f)
        return Topology.create_from_dict(topo, ecmp_ratio)

    @staticmethod
    def create_from_number(numSuperpods: int, numPerLayer: List[int], upBWs: List[int], peerBWs: List[int], upLatency: List[int], peerLatency: List[int], ecmp_ratio: float = 0.5) -> 'Topology':
        """
        Parameters:
            numSuperpods: int
            numPerLayer: [numPodsPerSuperpod, numRacksPerPod, numNodesPerRack, numGpusPerNode]
            upBWs: [upBW of superpod, upBW of pod, upBW of rack, upBW of node]
            peerBWs: [peerBW of superpod, peerBW of pod, peerBW of rack, peerBW of node]
            upLatency: [upLatency of superpod, upLatency of pod, upLatency of rack, upLatency of node]
            peerLatency: [peerLatency of superpod, peerLatency of pod, peerLatency of rack, peerLatency of node]
        """
        assert len(upBWs) == len(peerBWs) == len(upLatency) == len(peerLatency) == 4
        assert numSuperpods > 0
        assert all([numPerLayer[i] >= 0 for i in range(4)])
        assert all([upBWs[i] >= 0 for i in range(4)])
        assert all([peerBWs[i] >= 0 for i in range(4)])
        assert all([upLatency[i] >= 0 for i in range(4)])
        assert all([peerLatency[i] >= 0 for i in range(4)])

        numPodsPerSuperpod = numPerLayer[0]
        numRacksPerPod = numPerLayer[1]
        numNodesPerRack = numPerLayer[2]
        numGpusPerNode = numPerLayer[3]
        numRacksPerSuperpod = numPodsPerSuperpod * numRacksPerPod
        numNodesPerSuperpod = numRacksPerSuperpod * numNodesPerRack
        numNodesPerPod = numRacksPerPod * numNodesPerRack

        topo = []
        for i in range(numSuperpods):
            superpod = {
                "name": f"superpod-{i}",
                "upBW": upBWs[0],
                "peerBW": peerBWs[0],
                "upLatency": upLatency[0],
                "peerLatency": peerLatency[0],
                "child": []
            }
            for j in range(numPodsPerSuperpod):
                pod = {
                    "name": f"pod-{j + numPodsPerSuperpod * i}",
                    "upBW": upBWs[1],
                    "peerBW": peerBWs[1],
                    "upLatency": upLatency[1],
                    "peerLatency": peerLatency[1],
                    "child": []
                }
                for k in range(numRacksPerPod):
                    rack = {
                        "name": f"rack-{k + numRacksPerSuperpod * i + numRacksPerPod * j}",
                        "upBW": upBWs[2],
                        "peerBW": peerBWs[2],
                        "upLatency": upLatency[2],
                        "peerLatency": peerLatency[2],
                        "child": []
                    }
                    for l in range(numNodesPerRack):
                        node = {
                            "name": f"node-{l + numNodesPerSuperpod * i + numNodesPerPod * j + numNodesPerRack * k}",
                            "upBW": upBWs[3],
                            "peerBW": peerBWs[3],
                            "upLatency": upLatency[3],
                            "peerLatency": peerLatency[3],
                            "gpuNum": numGpusPerNode,
                            "child": []
                        }
                        rack["child"].append(node)
                    pod["child"].append(rack)
                superpod["child"].append(pod)
            topo.append(superpod)
        return Topology.create_from_dict(topo, ecmp_ratio)

def create_lucid_topo(ecmp_ratio: float = 0.5):
    """
    The approximated topology of Helios is a Spine-Leaf with 1024 GPUs.
    Refer to https://images.nvidia.com/content/pdf/dgx1-v100-system-architecture-whitepaper.pdf
    """
    numSuperpods = 1
    numPodsPerSuperpod = 1
    numRacksPerPod = 32
    numNodesPerRack = 4
    numGpusPerNode = 8
    numPerLayer = [numPodsPerSuperpod, numRacksPerPod, numNodesPerRack, numGpusPerNode]
    upBWs = [100, 100, 100, 100]
    peerBWs = [100, 100, 100, 100]
    upLatency = [0, 0, 0, 0]
    peerLatency = [0, 0, 0, 0]
    return Topology.create_from_number(numSuperpods, numPerLayer, upBWs, peerBWs, upLatency, peerLatency, ecmp_ratio=ecmp_ratio)

def create_crux_topo(singleTor=True):
    """
    The topology of Alibaba Crux with 2048 GPUs.
    Refer to Crux and https://github.com/aliyun/SimAI/blob/master/docs/Tutorial.md
    There are two types of topologies: singleTor and dualTor.
    """
    numSuperpods = 1
    numPodsPerSuperpod = 4
    if singleTor:
        numRacksPerPod = 8
        numNodesPerRack = 8
    else:
        numRacksPerPod = 4
        numNodesPerRack = 16
    numGpusPerNode = 8
    numPerLayer = [numPodsPerSuperpod, numRacksPerPod, numNodesPerRack, numGpusPerNode]
    upBWs = [100, 100, 100, 100]
    peerBWs = [100, 100, 100, 100]
    upLatency = [0, 0, 0, 0]
    peerLatency = [0, 0, 0, 0]
    return Topology.create_from_number(numSuperpods, numPerLayer, upBWs, peerBWs, upLatency, peerLatency, ecmp_ratio=0.5)


def create_rail_topo(numSUs=8, nodesPerSU=32, gpusPerNode=8, ecmp_ratio=0.5):
    """
    Rail-optimized topology (NVIDIA SuperPOD-style; paper 2-motivation "Generalization"):
    GPUs with the same index across a group of nodes connect to a common rail switch; the
    rails serving that node group form a scalable unit (SU), and SUs are interconnected by
    spines. PXN relays cross-rail traffic over NVLink, so ALL intra-SU traffic stays inside
    the SU and never contends -- the SU (not the rail) is the contention domain, and its
    uplink set is the spine-facing uplinks of its rail switches.

    In the leveled abstraction the SU is therefore exactly a "rack": we model it as the
    rack-level domain with nodesPerSU nodes, giving U = round(su_gpus / oversub) spine-facing
    uplinks per SU. Defaults: 8 SUs x 32 nodes x 8 GPUs = 2048 GPUs -- the same scale as
    create_crux_topo for apples-to-apples comparison; only the domain granularity changes
    (256-GPU SUs vs 64-GPU racks). Meta's production cluster is the 16k-GPU instance of
    this family (see create_meta_topo).

    ecmp_ratio only affects the LEGACY tree contention model (sampled collisions in
    update_link_bandwidth); under --network-model flow, collisions are explicit from the
    per-uplink flow assignment and this knob is ignored.
    """
    numSuperpods = 1
    numPodsPerSuperpod = 1
    numPerLayer = [numPodsPerSuperpod, numSUs, nodesPerSU, gpusPerNode]
    upBWs = [100, 100, 100, 100]
    peerBWs = [100, 100, 100, 100]
    upLatency = [0, 0, 0, 0]
    peerLatency = [0, 0, 0, 0]
    return Topology.create_from_number(numSuperpods, numPerLayer, upBWs, peerBWs, upLatency, peerLatency, ecmp_ratio=ecmp_ratio)


def create_meta_topo(ecmp_ratio: float = 0.2):
    """
    Meta's 16,000-GPU production cluster ("Revisiting Reliability in Large-Scale Machine
    Learning Research Clusters", arXiv:2410.21680) -- a rail-optimized fabric: 100 pods,
    each pod a scalable unit (SU) of 20 nodes x 8 GPUs (NVSwitch intra-node). Delegates to
    create_rail_topo, so the SU (160 GPUs) is the rack-level contention domain and its
    uplink set is the spine-facing uplinks of its rail switches.
    """
    return create_rail_topo(numSUs=100, nodesPerSU=20, gpusPerNode=8, ecmp_ratio=ecmp_ratio)
