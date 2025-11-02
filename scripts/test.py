import torch, time

print("---- PyTorch CUDA Check ----")
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise SystemExit("❌ CUDA not available. Check drivers / container runtime.")

device = torch.device("cuda")

# Warm-up GPU
print("\nWarming up GPU...")
a = torch.randn((1024, 1024), device=device)
for _ in range(5):
    b = a @ a
torch.cuda.synchronize()

# Benchmark
print("\nRunning matrix multiply benchmark...")
start = time.time()
iters = 50
for _ in range(iters):
    b = a @ a
torch.cuda.synchronize()
end = time.time()

time_per_iter = (end - start) / iters
gflops = (2 * 1024**3) / (time_per_iter * 1e9)

print(f"Avg time per iter: {time_per_iter*1000:.3f} ms")
print(f"Approx GPU GFLOPS: {gflops:.1f}")

print("\n✅ GPU test completed!")
