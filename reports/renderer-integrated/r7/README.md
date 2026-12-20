# Seven-line integration R7 · 2026-12-19

Apple M4 Pro, Blender 5.3.0, renderer 3208ff1. All eight workloads entered the Mac FIFO. 7 have paired timing diagnostics. 0 passed all required scene gates. The full speedup is unavailable. Neither component ratios nor partial films count as delivery measurements.

[Certified scores](summary.csv) omit missing references. [Fastest measured configurations](fastest-measured.csv) include unqualified times for profiling only. The largest measured overrun is classroom at 3.583 s above a tenth of the measured Cycles time. See [real-scene timing](production-timing.csv) for the 32, 64 and 128 spp ladder. The partial 256 spp cross-check is diagnostic only. The benchmark requires 512 spp. The integrated 181-frame movie took 32.035 s and missed the common F090 target. Cycles stopped after F042 due to a Metal InnocentVictim error.

Do not rerun the 720p speaker at 128 spp, seeds 233 or 2027. The paced 2027 test stopped on Metal trace command 17 before CPU fallback. Use per-scene energy readback to avoid relaunching interrupted configurations. The workspace evidence is under `neoblender-renderer/integrated/r7/` including the incident report, controls, acceptance records, original logs and discarded samples. Next revisions are listed separately in [pending-refs.txt](pending-refs.txt).
