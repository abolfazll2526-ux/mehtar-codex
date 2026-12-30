import time, resource, os
from perception import *

cv2.setNumThreads(1)


def bench():
    print("CPU", os.sched_getaffinity(0), flush=True)
    for h in (720, 1080):
        w = h * 16 // 9
        x = (
            np.random.default_rng(4)
            .integers(240, 580, (h, w, 1), dtype=np.uint16)
            .repeat(3, 2)
        )
        x[:, :, 0] += 25
        src = digest(x)
        for proxy in (False, True):
            times = []
            tracker = Tracker()
            for i in range(101):
                f = Frame(src, i, Fraction(1, 25), Fraction(25), "synthetic log")
                st = time.perf_counter()
                b = ingest(np.roll(x, i, axis=1), f, SONY, "full10")
                for op in ["IDT", "AP1", "RGC", "ODT", "EOTF"]:
                    b = b.step(op)
                p = palette(b, 4 if proxy else 1)
                tracker.update(f, p["chroma"])
                elapsed = (time.perf_counter() - st) * 1000
                if i == 0:
                    cold = elapsed
                else:
                    times.append(elapsed)
                print(h, proxy, i, elapsed, flush=True)
            print(
                "SUMMARY",
                h,
                proxy,
                cold,
                np.mean(times),
                np.percentile(times, 95),
                resource.getrusage(0).ru_maxrss,
                proc.cache_info(),
                flush=True,
            )


if __name__ == "__main__":
    bench()
