import os
import torch
import torch.distributed as dist

def run():
    local_rank = int(os.environ['LOCAL_RANK'])
    global_rank = int(os.environ['RANK'])
    world_size = int(os.environ['WORLD_SIZE'])

    # Initialize the process group with NCCL backend
    dist.init_process_group(
        backend='nccl',
        world_size=world_size,
        rank=global_rank
    )

    device = torch.device(f'cuda:{local_rank}')
    
    # Create a tensor on the assigned GPU
    tensor = torch.ones(1).to(device) * global_rank

    # Rank 0 sends tensor to all other ranks, others receive
    if global_rank == 0:
        for dst in range(1, world_size):
            dist.send(tensor=tensor, dst=dst)
            print(f'Rank 0 sent data to Rank {dst}')
    else:
        dist.recv(tensor=tensor, src=0)
        print(f'Rank {global_rank} received data from Rank 0: {tensor.item()}')

    dist.destroy_process_group()


if __name__ == "__main__":
    run()

