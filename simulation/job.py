import sys
from typing import List
from anytree import NodeMixin, RenderTree
from anytree.search import find
from anytree.exporter import UniqueDotExporter, DotExporter
from topo import Node
from utils import simLogger, compute_slow_down_factor
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from workload import Workload

class WNode(NodeMixin):
    def __init__(self, name, parent=None, weight=None):
        super(WNode, self).__init__()
        self.name = name
        self.parent = parent
        self.weight = weight

    def _post_detach(self, parent):
        self.weight = None

    def __str__(self):
        return f"{self.name} ({self.weight})"

    def set_parent(self, parent):
        self.parent = parent

    def set_weight(self, weight):
        self.weight = weight

    def get_parent(self):
        return self.parent
    
    def get_weight(self):
        return self.weight


class TopoTree:
    def __init__(self, nodes: List[Node], label: str):
        self.nodes = nodes
        self.root = None
        self.label = label

    def construct_topo_tree(self):
        # Dictionary to map original objects to their WNode representations
        wnode_map = {}
        
        # First pass: create WNodes for all objects in the hierarchy
        for node in self.nodes:
            current = node
            while current is not None:
                if current not in wnode_map:
                    wnode_map[current] = WNode(str(current), weight=0)
                current = current.parent

        # Second pass: establish parent-child relationships
        for node in self.nodes:
            current = node
            while current.parent is not None:
                wnode_map[current].set_parent(wnode_map[current.parent])
                current = current.parent

        # Find the root node (the one without a parent)
        for wnode in wnode_map.values():
            if wnode.get_parent() is None:
                self.root = wnode
                self.root.set_weight(0)
                break
        return

    def get_root(self):
        return self.root
    
    def visualize_tree(self):
        if self.root is None:
            print("Tree not constructed yet")
            return
        for pre, _, node in RenderTree(self.root):
            print(f"{pre}{node.name} ({node.weight})")

    def save_dot(self, filename: str):
        if self.root is None:
            print("Tree not constructed yet")
            return
        caption = f'label="{self.label}"'
        exporter = DotExporter(self.root, options = [caption])
        exporter.to_dotfile(filename + ".dot")
        # print(f"Topo tree saved to {filename}.dot")

    def save_png(self, filename: str):
        if self.root is None:
            print("Tree not constructed yet")
            return
        caption = f'label="{self.label}"'
        exporter = DotExporter(self.root, options = [caption])
        exporter.to_picture(filename + ".png")
        # print(f"Topo tree saved to {filename}.png")

    def get_node_by_name(self, name):
        node = find(self.root, lambda node: node.name == name)
        return node
    
    def get_weight_by_name(self, name):
        node = self.get_node_by_name(name)
        return node.get_weight()

    def set_weight_by_name(self, name, weight):
        node = self.get_node_by_name(name)
        node.set_weight(weight)

    def get_path(self, node1: str, node2: str):
        node1 = self.get_node_by_name(node1)
        node2 = self.get_node_by_name(node2)
        path1 = node1.path  # path from root to node1
        path2 = node2.path  # path from root to node2

        # Find lowest common ancestor (LCA)
        lca_index = 0
        for n1, n2 in zip(path1, path2):
            if n1 == n2:
                lca_index += 1
            else:
                break

        # Path from node1 up to LCA (excluding LCA)
        up_path = path1[lca_index:][::-1]  # reversed
        # Path from LCA down to node2 (including LCA)
        down_path = path2[lca_index-1:] if lca_index > 0 else path2
        # Full path from node1 to node2
        full_path = list(up_path) + list(down_path)
        return full_path
    

    @staticmethod
    def get_common_links(path1: list[WNode], path2: list[WNode]) -> list[(WNode, WNode)]:
        # Create sets of links from both paths
        links1 = set()
        links2 = set()

        # Extract links from path1
        for i in range(len(path1) - 1):
            # Sort the nodes in the link to ensure consistent ordering
            link = tuple(sorted([path1[i], path1[i + 1]], key=lambda x: x.name))
            links1.add(link)
        # Extract links from path2
        for i in range(len(path2) - 1):
            # Sort the nodes in the link to ensure consistent ordering
            link = tuple(sorted([path2[i], path2[i + 1]], key=lambda x: x.name))
            links2.add(link)

        common_links = list(links1.intersection(links2))
        return common_links


class Job:
    def __init__(self,
                 jobId="",
                 user="",
                 jobname="",
                 numGpus=0,
                 numNodes=0,
                 numCpus=0,
                 state="",
                 submitTime=0,
                 duration=0,
                 remain=0,
                 model="",
                 network_intensity="",
                 workload: Optional['Workload'] = None):
        # Init attributes
        self.jobId = str(jobId)
        self.user = user
        self.jobname = jobname
        self.numGpus = numGpus
        self.numNodes = numNodes
        self.numCpus = numCpus
        self.state = state
        self.submitTime = submitTime  
        self.duration = duration
        self.remain = remain

        # Optional workload annotation (set by Tracer.add_workload)
        self.model = model
        self.network_intensity = network_intensity
        self.workload = workload

        # States
        self.speed = 1 # default speed, will be updated based on topo tree
        self.overallSlowDownFactor = 0.0
        self.startTime = sys.maxsize
        self.endTime = sys.maxsize
        self.status = "pending"
        self.priority = 0
        self.ckptTime = 0
        self.queueLength = 0
        # Exact capacity snapshot from the first successful placement.  Micro-1
        # uses these values instead of reconstructing empty nodes from a later
        # cluster-state sample and GPU utilization.
        self.admissionFreeNodes = None
        self.admissionNodeDemand = None

        self.topoTree = None
        self.nodes: dict[Node, list[int]] = {}
        self.racks = set()
        self.pods = set()
        self.superpods = set()

        self.coNodeJobs = set()
        self.coRackJobs = set()
        self.coPodJobs = set()
        self.coSuperpodJobs = set()

        # These are for logging
        self.stageStartTime = 0
        self.stageContentJobs = set()
        self.stageSpeed = 1.0
        self.stages = [] # [(time, speed, contentionJobs), ...]


    def __str__(self):
        return f"Job(jobId={self.jobId}, numGpus={self.numGpus}, submitTime={self.submitTime}, duration={self.duration})"
    
    def __repr__(self):
        return self.__str__()
    
    def get_speed(self):
        return self.speed

    def set_speed(self, speed):
        self.speed = speed

    def get_submit_time(self):
        return self.submitTime
    
    def set_submit_time(self, submitTime):
        self.submitTime = submitTime

    def get_job_id(self):
        return self.jobId
    
    def set_job_id(self, jobId):
        self.jobId = jobId
    
    def get_start_time(self):
        return self.startTime
    
    def set_start_time(self, startTime):
        self.startTime = startTime

    def get_end_time(self):
        return self.endTime

    def set_end_time(self, endTime):
        self.endTime = endTime

    def get_ckpt_time(self):
        return self.ckptTime

    def set_ckpt_time(self, ckptTime):
        self.ckptTime = ckptTime

    def get_duration(self):
        return self.duration
    
    def get_real_duration(self):
        return self.endTime - self.startTime
    
    def get_remain(self):
        return self.remain

    def set_remain(self, remain):
        self.remain = remain

    def get_status(self):
        return self.status

    def set_status(self, status):
        self.status = status

    def get_num_gpus(self):
        return self.numGpus
    
    def get_queue_length(self):
        return self.queueLength
    
    def set_queue_length(self, queueLength):
        self.queueLength = queueLength

    # def get_net_intensity(self):
    #     return self.workload.get_bw()

    def reset(self):
        self.speed = 1
        self.overallSlowDownFactor = 0.0
        self.startTime = sys.maxsize
        self.endTime = sys.maxsize
        self.remain = self.duration
        self.status = "pending"
        self.admissionFreeNodes = None
        self.admissionNodeDemand = None
        self.topoTree = None
        self.nodes: dict[Node, list[int]] = {}
        self.racks = set()
        self.pods = set()
        self.superpods = set()

        self.coNodeJobs = set()
        self.coRackJobs = set()
        self.coPodJobs = set()
        self.coSuperpodJobs = set()

        self.stageContentJobs = set()

    def reset_for_preemption(self):
        self.speed = 1
        self.overallSlowDownFactor = 0.0
        self.topoTree = None
        self.nodes: dict[Node, list[int]] = {}
        self.racks = set()
        self.pods = set()
        self.superpods = set()

        self.coNodeJobs = set()
        self.coRackJobs = set()
        self.coPodJobs = set()
        self.coSuperpodJobs = set()

        self.stageContentJobs = (self, )
        self.stageSpeed = 1.0

    def _update_crossing(self, delta: int):
        """Incrementally maintain each domain's crossingCount (the uplink-set score) and
        flowCrossingCount (num_flows-weighted; MonkeyTree's fragmentation degree): +1/-1 on
        placement/release, only on domains this job crosses (is multi-domain at that level)."""
        flows = delta * getattr(self.workload, "num_flows", 1)
        if len(self.racks) > 1:
            for rack in sorted(self.racks, key=lambda d: d.name):
                rack.crossingCount += delta
                rack.flowCrossingCount += flows
        if len(self.pods) > 1:
            for pod in sorted(self.pods, key=lambda d: d.name):
                pod.crossingCount += delta
                pod.flowCrossingCount += flows
        if len(self.superpods) > 1:
            for superpod in sorted(self.superpods, key=lambda d: d.name):
                superpod.crossingCount += delta
                superpod.flowCrossingCount += flows

    def add_allocated_nodes(self, nodeGpus: dict):
        """
        nodeGpus: {node: [gpus]}
        """
        assert nodeGpus is not None
        for node, gpus in nodeGpus.items():
            if node not in self.nodes:
                assert isinstance(node, Node)
                self.nodes[node] = gpus
                self.racks.add(node.parent)
                self.pods.add(node.parent.parent)
                self.superpods.add(node.parent.parent.parent)
            else:
                self.nodes[node] += gpus
        self._update_crossing(+1)   # placement finalized -> bump crossing scores
        # identity of THIS placement: preemption/migration re-placements bump it, so
        # activation wakeups scheduled against an older placement can detect staleness
        self.placementVersion = getattr(self, "placementVersion", 0) + 1

    def release_allocated_nodes(self):
        self._update_crossing(-1)   # un-bump before releasing (racks still populated here)
        for node in self.nodes.keys():
            node.release_gpus(self.jobId)

    def get_allocated_nodes(self):
        return self.nodes.keys()
    
    def get_allocated_gpus(self):
        return sum(self.nodes.values(), [])

    def create_topo_tree(self):
        nodeList = list(self.nodes.keys())
        self.topoTree = TopoTree(nodeList, str(self))
        self.topoTree.construct_topo_tree()

    def visualize_topo_tree(self):
        if self.topoTree is None:
            simLogger.warning(f"Topo tree not constructed for job {self.jobId}")
            simLogger.warning(f"Automatically constructing topo tree for job {self.jobId}")
            self.create_topo_tree()
        self.topoTree.visualize_tree()

    def get_topo_tree(self):
        if self.topoTree is None:
            simLogger.warning(f"Topo tree not constructed for job {self.jobId}")
            simLogger.warning(f"Automatically constructing topo tree for job {self.jobId}")
            self.create_topo_tree()
        return self.topoTree
    
    def save_topo_tree_dot(self, filename: str):
        if self.topoTree is None:
            simLogger.warning(f"Topo tree not constructed for job {self.jobId}")
            simLogger.warning(f"Automatically constructing topo tree for job {self.jobId}")
            self.create_topo_tree()
        self.topoTree.save_dot(filename)

    def save_topo_tree_png(self, filename: str):
        if self.topoTree is None:
            simLogger.warning(f"Topo tree not constructed for job {self.jobId}")
            simLogger.warning(f"Automatically constructing topo tree for job {self.jobId}")
            self.create_topo_tree()
        self.topoTree.save_png(filename)

    def update_speed(self):
        if self.topoTree is None:
            simLogger.warning(f"Topo tree not constructed for job {self.jobId}")
            return
        # Get slow down factor for each level
        nodeSlowDownFactor = [self.topoTree.get_weight_by_name(node.name) for node in self.nodes.keys()]
        rackSlowDownFactor = [self.topoTree.get_weight_by_name(rack.name) for rack in sorted(self.racks, key=lambda d: d.name)]
        podSlowDownFactor = [self.topoTree.get_weight_by_name(pod.name) for pod in sorted(self.pods, key=lambda d: d.name)]
        superpodSlowDownFactor = [self.topoTree.get_weight_by_name(superpod.name) for superpod in sorted(self.superpods, key=lambda d: d.name)]

        # connect all slow down factor lists into one
        allSlowDownFactor = nodeSlowDownFactor + rackSlowDownFactor + podSlowDownFactor + superpodSlowDownFactor

        # Compute overall slow down factor as alpha-power mean across levels
        self.overallSlowDownFactor = compute_slow_down_factor(allSlowDownFactor)
        simLogger.debug(f"allSlowDownFactor: {allSlowDownFactor}")
        simLogger.debug(f"Overall slow down factor: {self.overallSlowDownFactor}")
        # Map slow down factor (>1 means slower) to speed (<=1 means slower)
        self.speed = 1.0 / (self.overallSlowDownFactor + 1)
