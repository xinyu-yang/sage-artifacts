import sys
import os
import random
import json
import logging
import datetime
from typing import List
import pandas as pd
import pydot


COLOR_BREWER = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d", "#6a3d9a", "#ff7f00", "#cab2d6", "#ffff99", "#b15928"]
ALPHA = 2


def get_available_schedulers():
    return ["fifo", "sjf", "srtf", "qssf", "lucid", "tiresias"]


def setup_logger(log_env="XLOG_LEVEL", level="INFO"):
    WORLD_RANK = os.getenv("RANK") if os.getenv("RANK") != None else "0"

    logger = logging.getLogger(f"{log_env}_{WORLD_RANK}")

    log_level = os.environ.get(log_env.upper(), level).upper()
    print(f"The log level of {log_env}'s console handler is {log_level}")

    logger.setLevel("DEBUG")

    # Remove existing console handlers
    for handler in logger.handlers[:]:
        print(f">>> Removing handler {handler}")
        logger.removeHandler(handler)

    # Create a formatter and add it to the handlers
    formatter = logging.Formatter('[%(levelname)s %(asctime)s] %(name)s (%(pathname)s:%(lineno)d): %(message)s')

    # Create a console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)

    # Add the handlers to the logger
    logger.addHandler(console_handler)
    # Prevent log messages from propagating to ancestor loggers
    logger.propagate = False
    return logger


def add_file_logger(logger: logging.Logger, logLevel="DEBUG", fileName="log"):
    print(f"The log level of {logger.name}'s file handler is {logLevel}")

    # Create a formatter and add it to the handlers
    formatter = logging.Formatter('[%(levelname)s %(asctime)s] %(name)s (%(pathname)s:%(lineno)d): %(message)s')

    # Create a file handler for this process
    file_handler = logging.FileHandler(f"{fileName}.txt", mode="w")
    file_handler.setLevel(logLevel)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Prevent additional handlers from being added
    def locked_addHandler():
        raise RuntimeError("Adding handlers to this logger is prohibited")
    logger.addHandler = locked_addHandler.__get__(logger, logging.Logger)
    return logger



def subset_sum_with_solution(nums, target):
    """
    This function is used to find a subset of nums that sums to target.
    It returns a boolean indicating if such a subset exists and the subset itself.
    We use this function to achieve *best-fit* allocation of GPUs.
    *best-fit*: result in the least amount of fragmented GPUs.
    """
    n = len(nums)
    # dp[i][j] = True if subset of first i nums sums to j
    dp = [[False] * (target + 1) for _ in range(n + 1)]
    # To reconstruct path, store if current number is included
    choice = [[False] * (target + 1) for _ in range(n + 1)]
    
    for i in range(n + 1):
        dp[i][0] = True  # sum 0 is always possible
    
    for i in range(1, n + 1):
        for j in range(1, target + 1):
            if nums[i-1] > j:
                dp[i][j] = dp[i-1][j]
            else:
                # Check if excluding or including nums[i-1] works
                if dp[i-1][j]:
                    dp[i][j] = True
                elif dp[i-1][j - nums[i-1]]:
                    dp[i][j] = True
                    choice[i][j] = True  # mark that nums[i-1] is included

    if not dp[n][target]:
        return None

    # Reconstruct subset
    subset = {} # index -> num
    i, j = n, target
    while j > 0 and i > 0:
        if choice[i][j]:
            subset[i-1] = nums[i-1]
            j -= nums[i-1]
        i -= 1

    # Reverse the subset
    subset = {k: v for k, v in sorted(subset.items(), key=lambda item: item[0], reverse=False)}
    return subset


def merge_graphs(graphList: List[str]):
    """
    This function is used to merge a list of graphs into a single graph.
    """
    mergedGraph = pydot.Dot(graph_type="digraph")
    nodes = {}
    labels= []

    for idx, graphFile in enumerate(graphList):
        graph = pydot.graph_from_dot_file(graphFile + ".dot")[0]
        color = COLOR_BREWER[idx % len(COLOR_BREWER)]
        labels.append(f'<font color="{color}">{graph.get_label()[1:-1]}</font>')

        for node in graph.get_nodes():
            name = node.get_name()
            if name not in nodes:
                nodes[name] = node
                # The quotation mark itself is parts of name like '"node-1"'.
                # ! Note that everything you get from graph is wrapped with quotation marks.
                if name[1:-1].startswith("node-"):
                    node.set_shape("ellipse")
                    node.set_color(color)
                else:
                    node.set_shape("box")
                mergedGraph.add_node(node)

        for edge in graph.get_edges():
            edge.set_color(color)
            mergedGraph.add_edge(edge)

    joined_labels = "<br/>".join(labels)
    mergedGraph.set_label(f'<{joined_labels}>')
    # print(mergedGraph.get_label())
    return mergedGraph


def compute_slow_down_factor(slowDownFactorList: List[float]):
    """
    Compute the slow down factor of a list of slow down factors.
    """
    return sum(f ** ALPHA for f in slowDownFactorList) ** (1 / ALPHA)


simLogger = setup_logger(log_env="SIM_LOG", level="INFO")
