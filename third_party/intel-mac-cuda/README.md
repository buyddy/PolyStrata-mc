# intel-mac-cuda's macuda CUDA shim (vendored)

PolyStrata-mc's Intel Mac build (an NVIDIA card in an Intel Mac or Hackintosh, `STRATA_ENABLE_MACUDA=ON`) links
these libraries in place of NVIDIA's CUDA runtime and cuBLAS:

- **libtinycudart**: the CUDA runtime API
- **libtinycublas**: the cuBLAS calls the engine makes
- **libtinynv**: the user-space driver underneath them

They talk to the card through intel-mac-cuda's kernel extension and its firmware server, `tinygpu-fw-server`. Both
must be installed first; see [docs/MAC_INTEL_CUDA.md](../../docs/MAC_INTEL_CUDA.md).

**Source:** <https://github.com/buyddy/intel-mac-cuda> at commit `8e730e5` ("Driver kit 0.2.6: a synchronise waits
for launches still in the chain"). Copied unchanged, in the same layout as there, so the shim's relative includes work as they are:

- `vendor/macuda/cuda-shim/`: only the files git tracks there
- `vendor/macuda/LICENSE`, `LICENSE.tinygrad` and `NOTICE`
- `driver/fw-server/fw_proto.h`: the wire protocol between the shim and `tinygpu-fw-server`
- `LICENSE`: intel-mac-cuda's own

The copy is kept here so this repository builds on its own, whatever intel-mac-cuda's later versions change.

**Firmware server protocol.** The shim speaks `fw_proto.h` to the `tinygpu-fw-server` you installed. That server
came with intel-mac-cuda's driver kit, not from this repository. At `8e730e5` the server is version 1.5.0, which
adds virtual memory management (`cuMem*`): with it, strata-poly grows its attention cache with the conversation and
gives the room back afterwards. With an older server everything else works and the attention cache is allocated in
full at load, as before. If a later driver kit changes the protocol, update this copy to match.

**To update:** copy the same paths from a newer intel-mac-cuda commit. Then rebuild the shim
(`tools/build_macuda_shim.sh`) and the engine, and change the commit above.

**Not included:**
- **NVIDIA's CUDA Toolkit headers.** They are covered by the CUDA Toolkit EULA. `tools/build_macuda_shim.sh` copies
  them into `vendor/macuda/cuda-shim/cuda-13/` (gitignored), out of the same Docker image that compiles the device
  code.
- **The build outputs.** `vendor/macuda/cuda-shim/.gitignore` and `.gitignore` here keep them out of git.

**License:** MIT, both intel-mac-cuda and macuda. libtinynv is a C port of tinygrad's user-space NVIDIA driver, also
MIT. See the `LICENSE`, `LICENSE.tinygrad` and `NOTICE` files.
