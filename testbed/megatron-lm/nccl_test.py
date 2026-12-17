import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def run(rank, world_size):
    dist.init_process_group(
        backend='nccl',
        init_method='tcp://127.0.0.1:29500',
        rank=rank,
        world_size=world_size
    )
    device = torch.device('cuda', rank)
    tensor = torch.ones(1).to(device) * rank
    dist.all_reduce(tensor)
    print(f'Rank {rank} has tensor {tensor.item()}')
    dist.destroy_process_group()

if __name__ == '__main__':
    world_size = torch.cuda.device_count()
    mp.spawn(run, args=(world_size,), nprocs=world_size, join=True)
