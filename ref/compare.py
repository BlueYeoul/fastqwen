"""compare.py REF.npy ENGINE.bin  -> max abs / rel error and argmax agreement"""
import sys, numpy as np
ref = np.load(sys.argv[1]); got = np.fromfile(sys.argv[2], dtype=np.float32).reshape(ref.shape)
err = np.abs(ref - got).max(1); scale = np.abs(ref).max(1)
print(f"{sys.argv[2]}: max|d|={err.max():.3e}  max rel={(err/scale).max():.3e}  argmax agree {(ref.argmax(1)==got.argmax(1)).mean()*100:.0f}%")
for t in range(len(ref)):
    if err[t]/scale[t] > 1e-2: print("  pos", t, "rel", err[t]/scale[t])
sys.exit(0 if (err/scale).max() < 1e-2 else 1)
