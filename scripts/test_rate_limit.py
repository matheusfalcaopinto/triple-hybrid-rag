"""
Test RateLimiter functionality to ensure correct backoff.
"""
import asyncio
import time
import logging
from triple_hybrid_rag.core.rate_limiter import RateLimiter

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger("test_rate_limit")

async def test_rpm_limit():
    """Test RPM limiting."""
    print(f"\n=== Testing RPM Limit (Limit: 10 RPM) ===")
    limiter = RateLimiter(rpm_limit=10, tpm_limit=10000)
    
    start_time = time.time()
    
    # Try to make 15 requests (should take ~1 minute for the last 5 ideally, 
    # but with sliding window and 1s resolution, it might be faster if not fully blocked.
    # Actually, 10 requests allowed instantly. 11th requests blocks until oldest expires (60s).
    # To test quickly, we use a small window size.
    
    limiter.window_size = 2.0  # 2 second window
    print(f"Window size: {limiter.window_size}s")
    
    for i in range(15):
        await limiter.acquire(tokens=1)
        print(f"Request {i+1} acquired at {time.time() - start_time:.2f}s")
    
    total_time = time.time() - start_time
    print(f"Total time for 15 requests with 10 RPM limit (2s window): {total_time:.2f}s")
    
    # Expected: 10 requests instant, next 5 take >2s wait
    if total_time > 1.8:
        print("✅ RPM Limit working (requests were slowed down)")
    else:
        print("❌ RPM Limit failed (too fast)")

async def test_tpm_limit():
    """Test TPM limiting."""
    print(f"\n=== Testing TPM Limit (Limit: 100 TPM) ===")
    limiter = RateLimiter(rpm_limit=100, tpm_limit=100)
    limiter.window_size = 2.0  # 2 second window
    
    start_time = time.time()
    
    # Request 1: 60 tokens (OK)
    await limiter.acquire(tokens=60)
    print(f"Req 1 (60 tokens) acquired at {time.time() - start_time:.2f}s")
    
    # Request 2: 30 tokens (OK, total 90)
    await limiter.acquire(tokens=30)
    print(f"Req 2 (30 tokens) acquired at {time.time() - start_time:.2f}s")
    
    # Request 3: 20 tokens (Should block, total 110 > 100)
    print("Requesting 20 tokens (should block)...")
    await limiter.acquire(tokens=20)
    print(f"Req 3 (20 tokens) acquired at {time.time() - start_time:.2f}s")
    
    total_time = time.time() - start_time
    
    if total_time > 1.8:
         print("✅ TPM Limit working (requests were slowed down)")
    else:
         print("❌ TPM Limit failed (too fast)")

if __name__ == "__main__":
    asyncio.run(test_rpm_limit())
    asyncio.run(test_tpm_limit())
