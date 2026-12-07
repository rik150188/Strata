# Qwen4 35B-A3B with MTP on Strata (AMD, Linux)

This branch, `qwen4-r9700`, is a fork of [Strata](https://github.com/Niko1221/Strata) by Niko1221.
It starts at upstream main `209be8e612f987e3f1ccb76f74e2dd16368106eb` (2026-12-05, engine 0.1.75.2).
It adds very little to upstream: the IQ2 down kernels the ISTA files need, an exact IQ1_S -> IQ1_M step in
upstream's split tool, and tests. Everything else here is upstream's own engine, tools and server.

What this file adds is a tested recipe for an AMD card under Linux, with MTP (the model's own draft layer) on:

- **Route 2: Unsloth UD-Q4_K_S** (34.2 GB) with Unsloth's MTP sidecar (2.0 GB).
- **Route 3: ISTA-DASLab GSQ-RCO IQ2_S or IQ3_XXS** (13.4 or 15.5 GB, plus a shared 21.8 GB n-gram table), with
  the draft layer that is already inside ISTA's file. This is the light route.

> **Route 1, the easy route, is upstream's.** Upstream Strata runs Qwen4 itself, with ready-made installers and its
> own Qwen4 packs. No compiling is needed there. See the
> [upstream releases](https://github.com/Niko1221/Strata/releases). This file is the long route: a build from source,
> for Unsloth's Q4_K_S file and the ISTA files.

## What we tested, and what we did not

Tested on one machine:

- Card: AMD Radeon AI PRO R9700 (gfx1201, 32 GB)
- CPU and RAM: a 16-core AMD Ryzen, 60 GB RAM
- System: Ubuntu 26.04.1, kernel 7.0 with its own amdgpu driver
- ROCm: AMD's pip ROCm SDK 10.1.0 (no system ROCm, no sudo for the build)
- Tools: GCC 15.2, CMake 4.2, Ninja 1.13, Python 3.14

**Not tested by us:** Windows, NVIDIA cards, other AMD cards (also not the 16 GB RX 9070 and 9070 XT), ROCm 10.2 or
other versions, a PC with 16 GB RAM, long prompts (we used short ones and 4K/16K reading tests), and a cold start where
the model files are not yet in RAM.

## What this branch changes

Six commits on top of upstream main:

1. **IQ2 down kernels** (cobra91, upstream pull request #7896, unchanged). The expert kernels take IQ2_XXS, IQ2_XS and
   IQ2_S as "down" weights. The ISTA files need them.
2. **Tests and lists** (AI Run Lab). Parity tests for the IQ2/IQ3 downs at the Qwen4 shape (they passed on the R9700),
   `terminal/tools/qwen4_intake.py` lists the new downs, and `native_expert_parity --load-check` uses the compiled shape
   instead of a fixed 48 x 512.
3. **IQ1_S -> IQ1_M in `terminal/tools/qwen4_split_gguf.py`** (AI Run Lab). In the ISTA IQ2_S file, 6 expert tensors are
   IQ1_S, which no expert kernel takes. The split tool now writes them as IQ1_M. Every weight keeps the same value, bit
   for bit. Files without IQ1_S are written byte for byte as before.
4. **One more Python list** (AI Run Lab): `terminal/strata_control/q36_types.py` mirrors the kernel list again.
5. **This file, `tools/qwen4/` and `configs/qwen4/`** (AI Run Lab): a build script, a start script and example configs.
6. **Route 2 measurements** (AI Run Lab): the route 2 speed table, the `route2-q4_k_s-15gb` example and the findings of
   a second test from a clean clone.

Route 3 needs commits 1-4. Route 2 (Unsloth) uses no expert type that they add: its experts are Q4_K or IQ4_XS
(gate/up) and Q5_K (down), which upstream main already takes. We ran route 2 only on this branch, not on plain main.

## Steps (AMD + Linux)

The steps assume this layout. Use the same names and the config step needs no editing.

| What | Where |
|---|---|
| this repository | `~/strata-qwen4` |
| AMD's ROCm SDK (a Python venv) | `~/rocm-sdk` |
| model files | `~/models/qwen4` |

Disk space, counted with the ROCm SDK (7 GB) and the build (under 1 GB):

- Route 3, IQ2_S: about 58 GB during the steps (35 GB download, 13 GB trunk view, 2 GB pack, 0.5 GB drafter).
  About 45 GB after you delete the downloaded model file in step 6.
- Route 2, Q4_K_S: about 68 GB during the steps (36 GB download, 22 GB trunk view, 0.8 GB pack, 0.9 GB drafter).
  About 43 GB after you delete shard 1 and the sidecar in step 6.

An NVMe drive is best: the engine reads the n-gram table from it while it runs.

### 1. Prepare Linux

```bash
sudo apt update
sudo apt install -y build-essential cmake ninja-build git python3-venv
sudo usermod -aG render,video "$USER"
```

Log out and back in after `usermod`. Your account can then use the card (`/dev/kfd`, `/dev/dri`).
If `usermod` says that group `render` does not exist, run `sudo usermod -aG video "$USER"` instead. We saw that
message in a bare Ubuntu container without that group. There the `video` line ran without an error; whether the card
then works for your account is not tested by us.
The amdgpu driver is already part of the Ubuntu kernel. Upstream asks for CMake 3.24 or newer.

### 2. Install AMD's ROCm SDK (no sudo)

```bash
python3 -m venv ~/rocm-sdk
~/rocm-sdk/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel,device-gfx1201]==10.1.0"
~/rocm-sdk/bin/rocm-sdk path --root
```

This downloads about 1.7 GB (about 6.6 GB installed) into `~/rocm-sdk`. Nothing outside that folder changes.
`device-gfx1201` is for the R9700, RX 9070 XT and RX 9070. We tested 10.1.0.

### 3. Get the source and build the engine

```bash
git clone -b qwen4-r9700 https://github.com/rik150188/Strata.git ~/strata-qwen4
cd ~/strata-qwen4
tools/qwen4/build-amd.sh ~/rocm-sdk
```

This is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata); the branch `qwen4-r9700` holds the Qwen4
files described here.

The script builds `build-q4lite/strata` for one model shape (`q4_lite` = Qwen4 35B-A3B) and one card type
(`gfx1201`). It ends with `built: ... (model shape: q4_lite)` and the two library folders for the config.
The build downloads nothing. On our 16-core CPU it took a few minutes with 8 jobs.

Options: `ARCH=gfx1200` (or another target) for another card, `PORTABLE=1` for a binary that runs on any x86-64 CPU
with AVX2, `JOBS=4` if the build runs out of RAM.

Do not run `./build-q4lite/strata` by hand without the ROCm libraries on `LD_LIBRARY_PATH`: it stops with
"libhipblas... cannot open shared object file". The start script in step 8 sets that path for you.

### 4. Python for the server and the tools

```bash
cd ~/strata-qwen4
python3 -m venv .venv
.venv/bin/pip install -r terminal/requirements.txt
```

These are upstream's pinned packages (numpy, jinja2, regex and a few more; the venv is about 130 MB). The model tools read GGUF
files with the copy of llama.cpp's `gguf-py` that upstream keeps in `engine/third_party/strata-gguf-py`, so nothing
else is fetched.

For the download you also need Hugging Face's `hf` command. We keep it in its own venv:

```bash
python3 -m venv ~/hf-cli && ~/hf-cli/bin/pip install -U huggingface_hub
```

Without an account, `hf` may warn that you send unauthenticated requests. You can ignore that.

### 5. Download a model

Pick one route. The files are Apache-2.0 and need no account.

**Route 2: Unsloth UD-Q4_K_S and its MTP sidecar (36.2 GB, three files)**

```bash
~/hf-cli/bin/hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_S/*" --include "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" \
  --revision 85a51187d937d87d799be9a10fa30732ee31432c --local-dir ~/models/qwen4/gguf-unsloth
sha256sum ~/models/qwen4/gguf-unsloth/UD-Q4_K_S/*.gguf ~/models/qwen4/gguf-unsloth/MTP/*.gguf
```

The revision is the one upstream Strata pins for this repository. The hashes must be:

```text
2c7ff82385a3c49321cc38c45f9f69b637d896237ee9d8111c3dbe7b6c5e79df  Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf  (22.7 GB)
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4  Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf  (11.5 GB)
397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89  mtp-Qwen4-35B-A3B-Q8_0.gguf                  (2.0 GB)
```

Shard 1 holds the model. Shard 2 is the n-gram (engram) table. The sidecar is the MTP draft layer in Q8_0.

**Route 3: ISTA-DASLab GSQ-RCO, IQ2_S (light) or IQ3_XXS**

```bash
~/hf-cli/bin/hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --revision e16ce2d2a5dd6d30fbb0b65b53b98043a484ffce --local-dir ~/models/qwen4/gguf-ista
sha256sum ~/models/qwen4/gguf-ista/*.gguf ~/models/qwen4/gguf-ista/ngram/*.gguf
```

For IQ3_XXS, change `IQ2_S` to `IQ3_XXS` in the file name. The hashes must be:

```text
69d0b85a261668d35177ec19c25cbbc813554febd217c8245ae47c21ed9f03e3  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf   (13.39 GB)
187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d  Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf (15.54 GB)
537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf             (21.76 GB)
```

The n-gram table is shared by every ISTA build. You need it once. ISTA's file carries its own draft layer, so route 3
needs no sidecar.

### 6. Make the model ready for Strata

All tools are upstream's, in `terminal/tools/`. Run them from `~/strata-qwen4`. Set `M` once:

```bash
cd ~/strata-qwen4
M=~/models/qwen4
.venv/bin/python terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out $M/expert-profile-40x256.bin
```

The last line writes the neutral expert profile (40 layers x 256 experts). Both routes use it.

**Route 2 (Unsloth Q4_K_S):**

```bash
mkdir -p $M/unsloth-q4_k_s
.venv/bin/python terminal/tools/qwen4_split_gguf.py --gguf $M/gguf-unsloth/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf --out $M/unsloth-q4_k_s/trunk40.gguf
.venv/bin/python terminal/tools/iq_pack.py --gguf $M/unsloth-q4_k_s/trunk40.gguf --out $M/unsloth-q4_k_s/pack --compat-bf16
.venv/bin/python terminal/tools/qwen4_mtp_rt.py --gguf $M/gguf-unsloth/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --out $M/mtp-unsloth --experts native
cp terminal/data/draft_vocab.bin $M/mtp-unsloth/
```

**Route 3 (ISTA IQ2_S; for IQ3_XXS write `IQ3_XXS` and `iq3_xxs`):**

```bash
mkdir -p $M/ista-iq2_s
.venv/bin/python terminal/tools/qwen4_split_gguf.py --gguf $M/gguf-ista/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf --out $M/ista-iq2_s/trunk40.gguf
.venv/bin/python terminal/tools/iq_pack.py --gguf $M/ista-iq2_s/trunk40.gguf --out $M/ista-iq2_s/pack --compat-bf16
.venv/bin/python terminal/tools/qwen4_mtp_rt.py --gguf $M/gguf-ista/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf --out $M/mtp-ista --experts native
cp terminal/data/draft_vocab.bin $M/mtp-ista/
```

What the tools do:

- **Split** (`qwen4_split_gguf.py`). The GGUF has 41 blocks: 40 model layers and the draft layer. llama.cpp's Qwen4
  files also join some pairs of weights into one tensor. The split writes a 40-layer "trunk view" with the separate
  names Strata reads, as byte-exact slices (nothing is re-quantized). In the ISTA IQ2_S file it also turns the 6 IQ1_S
  expert tensors into IQ1_M, which keeps every weight bit for bit. The n-gram table is not copied: the engine reads it
  from shard 2 (route 2) or ISTA's `ngram` file (route 3) while it runs. The tool does not make the output folder,
  hence the `mkdir -p` line.
- **Pack** (`iq_pack.py`). Writes the small non-expert weights in Strata's own form, plus the tokenizer and the chat
  template. The experts stay in the trunk view and are read from there.
- **Profile** (`make_profile.py`). The engine fills the card's expert slots in the order of this file. A neutral order
  is fine.
- **Drafter** (`qwen4_mtp_rt.py --experts native`). Turns the draft layer into the folder that `--mtp` reads. With
  `native` the drafter's experts keep their own bytes (Q8_0 from Unsloth's sidecar, Q4_K from ISTA's file).
  `draft_vocab.bin` is upstream's default token subset for the draft head. ISTA's IQ2_S and IQ3_XXS files carry the same
  draft layer, byte for byte, so one `mtp-ista` folder serves both. (Unsloth's shard 1 also has a draft layer; the
  split says "+1 MTP left out". We use the sidecar, as upstream's Qwen4 page does.)

Times on our machine (NVMe, files already in RAM): an ISTA split took 14-16 s, the Q4_K_S split 41 s, a pack 10-15 s,
a drafter 2 s.

Our outputs had these hashes. You can compare yours (`sha256sum`):

```text
18d29acef92776d759af927247277e3a4577786ab4f26518aca6cb1d243270d5  ista-iq2_s/trunk40.gguf     (12,937,354,560 bytes)
9d64929a3823271cf857eeae5e2e237c706dbbdb3fa5d976af8540be27d0a23b  ista-iq3_xxs/trunk40.gguf   (15,051,128,128 bytes)
d2a20ff0c00e5d59b0a8b1b47b8054978ca07b1bb6a2374094c6c87911fa6844  unsloth-q4_k_s/trunk40.gguf (22,061,628,544 bytes)
2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c  expert-profile-40x256.bin  (81,944 bytes)
09771c037b639c4d6594079887ec922e06ba826dad48523e209c69670258f25a  mtp-ista/experts.bin
cff344862215899669e3eff8c52212c8bb88c07ebffbd39c2c05715f41b53d02  mtp-ista/dense.bin
1a5c664e05796ecb46cf2dccf53f0c8b7725862798f740b88df5fae4ee9b067b  mtp-unsloth/experts.bin
e2a8a5de2682c9b7f7f293745cd06058debab3c2e9807b6413d1a04ba646450d  mtp-unsloth/dense.bin
```

After this step you can free space:
- Route 2: delete `$M/gguf-unsloth/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf` (22.7 GB) and the folder
  `$M/gguf-unsloth/MTP` (2.0 GB). **Keep shard 2** (`...-00002-of-00002.gguf`): the engine reads it while it runs.
- Route 3: delete `$M/gguf-ista/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` (13.4 GB). **Keep the `ngram` folder**:
  the engine reads it while it runs.

### 7. Write your config

Each example config is one setting (see [Pick a config](#pick-a-config)). Copy one and fill in two placeholders:
`/home/YOU` (your home folder) and `<SP>` (the SDK's `site-packages` folder):

```bash
cd ~/strata-qwen4
SP=$(dirname "$(~/rocm-sdk/bin/rocm-sdk path --root)")
sed -e "s#/home/YOU#$HOME#g" -e "s#<SP>#$SP#g" configs/qwen4/route3-ista-iq2_s.example.json > ~/models/qwen4/qwen4.json
```

For route 2 use `route2-q4_k_s-15gb.example.json` or `route2-q4_k_s.example.json` instead (see the table below; it
lists all eight).

What the parts of a config mean:

- `exe`, `cwd`: the engine you built and this repository.
- `tokenizer`, `--pack`: the pack from step 6. `--native` and `--native-dense-gguf`: the trunk view (both must name it).
- `--ple-gguf`: the n-gram table (route 2: Unsloth's shard 2; route 3: ISTA's `ngram` file).
  `--ple-io direct` reads it straight from the SSD, without filling the RAM.
- `--expert-profile`: the profile from step 6.
- `--expert-cache`: how many experts live on the card. `auto` fills what fits after the other weights, the draft
  layer and `--vram-reserve-mib`. A number such as `1024` is a fixed budget: room for that many of the largest
  experts (with ISTA IQ2_S that held 1,401 experts, 1.29 GiB).
- `--mtp`, `--spec 3`, `--spec-min-p 0.5`: the draft layer. It proposes up to 3 tokens per step, and the model checks
  them all at once. These are upstream's own defaults for Qwen4 with MTP.
- `--max-context`: the longest conversation in tokens. `--prefill 4096`: prompt chunk size. `--kv fp16`: the
  attention cache format.
- `--vram-reserve-mib`: VRAM the engine leaves free for other programs.
- `env` `STRATA_NO_ARENA_THP=1`: from upstream's Qwen4 recipe.
- `lib_dirs`: the ROCm library folders. The engine has no built-in library path. `build-amd.sh` prints the exact line.
- `host` `127.0.0.1`: the server listens on this PC only. The examples have no `api_key`, so the server asks for no
  key. Add `"api_key": "<a long random string>"` if you open it to your network.

JSON does not expand `~`, so every path must be a full path.

### 8. Start the server

```bash
cd ~/strata-qwen4
tools/qwen4/start.sh ~/models/qwen4/qwen4.json
```

This runs upstream's server (`terminal/serve/server.py`) on `http://127.0.0.1:8095/v1` (OpenAI-style API).
A second argument picks another port: `tools/qwen4/start.sh ~/models/qwen4/qwen4.json 8096`.
The script refuses a config that still has `/home/YOU` or `<SP>` in it. Stop the server with Ctrl+C.
An ISTA model loaded in 11-15 s on our machine, Unsloth Q4_K_S in 23-34 s.

### 9. Check that it answers, and that MTP is on

```bash
curl -s http://127.0.0.1:8095/health
curl -s http://127.0.0.1:8095/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 17 + 25? Answer with the number only."}],"max_tokens":64,"temperature":0,"reasoning_effort":"none"}'
grep "strata mtp" ~/models/qwen4/engine-*.log
```

`/health` says `"loaded": true` when the model is ready. The answer should be 42.

The last line must show `strata mtp: draft layer loaded (...)`. If the card is short of memory, the engine starts
**without** the draft layer and says so in the same log ("this start runs without the draft layer"). It still
answers, but without the MTP speed-up. Then lower `--vram-reserve-mib`, `--max-context` or the `--expert-cache`
budget, or close other programs that use the card.

### 10. Connect an app

Any app that talks to an OpenAI-style server should work: use the address `http://127.0.0.1:8095/v1` and any key
(or none). In Open WebUI that is Settings > Connections > "+" next to the OpenAI connections (we have not tested
Open WebUI with this server). Keep the app on its own port (Open WebUI uses 8080).

Thinking: a request picks it with `reasoning_effort` (`"none"` turns it off, as in step 9). Our speed tests ran with
thinking off.

## Pick a config

| Example (`configs/qwen4/`) | Model | Drafter | Experts on the card | Reserve | Engine VRAM on our card |
|---|---|---|---|---|---|
| `route3-ista-iq2_s` | ISTA IQ2_S | ISTA's own | `auto` (all 10,240 fitted) | 3072 MiB | 13.6 GiB (13,892 MiB) |
| `route3-ista-iq3_xxs` | ISTA IQ3_XXS | ISTA's own | `auto` (all 10,240 fitted) | 3072 MiB | 15.6 GiB (15,932 MiB) |
| `route3-ista-iq2_s-16gb` | ISTA IQ2_S | ISTA's own | `auto` | 1024 MiB | not tested (for a 16 GB card) |
| `route3-ista-iq2_s-small` | ISTA IQ2_S | ISTA's own | budget `1024` (1,401 experts) | 1024 MiB | 5.4 GiB (5,580 MiB) |
| `route2-q4_k_s` | Unsloth UD-Q4_K_S | Unsloth sidecar (Q8_0) | `auto` | 3072 MiB | about 23-24 GiB with all experts (estimate, not measured); see below |
| `route2-q4_k_s-15gb` | Unsloth UD-Q4_K_S | Unsloth sidecar (Q8_0) | budget `5632` (5,671 experts) | 3072 MiB | 15.2 GiB (15,514 MiB) |
| `route2-q4_k_s-16gb` | Unsloth UD-Q4_K_S | Unsloth sidecar (Q8_0) | `auto` | 1024 MiB | not tested (for a 16 GB card) |
| `route2-q4_k_s-small` | Unsloth UD-Q4_K_S | Unsloth sidecar (Q8_0) | budget `1024` (1,031 experts) | 1024 MiB | 7.0 GiB (7,139 MiB) |

All eight use a 32K context, `--spec 3 --spec-min-p 0.5` and `--ple-io direct`.
Engine VRAM = the card's used memory with the engine loaded minus just before the start (1 GiB = 1,024 MiB).

- **32 GB card (R9700):** `route3-ista-iq2_s` is the fastest we measured. `route3-ista-iq3_xxs` is slightly more
  accurate on ISTA's own benchmarks and uses 2 GB more.
- **Route 2 on a 32 GB card:** `route2-q4_k_s` (all experts) needs the card nearly to itself. We could not measure it:
  other programs used 10.8 GB of our card. There `auto` took 19.8 GiB (20,239 MiB, 10,166 of the 10,240 experts),
  the card ran full during the load and the tests, and writing fell to 1-15 tok/s. The estimate of 23-24 GiB is the
  `-15gb` run's 5.2 GiB for everything except the experts, plus 18.0 GiB for all 10,240 experts. If other programs use
  your card, start from `route2-q4_k_s-15gb` (measured, below) and raise the budget step by step.
- **`auto` and other programs:** `auto` leaves `--vram-reserve-mib` free at the start. Later, the engine's prompt
  buffers and other programs can use up that room. Keep an eye on the card's free memory the first time; a full
  card makes the engine very slow.
- **16 GB card (RX 9070, 9070 XT):** start from a `-16gb` example. It is the all-experts example with a 1024 MiB
  reserve, so `auto` uses what is free on your card. **Not tested by us.** Check the log for
  `draft layer loaded` (step 9).
- **8 GB card:** start from a `-small` example. With ISTA IQ2_S it took 5.4 GiB on our card. **Not tested by us on an
  8 GB card**, and on a PC with 16 GB of RAM the experts that are not on the card come from the SSD, which is slower
  (not measured).

### Speed (route 3, measured)

Conditions:

- AMD Radeon AI PRO R9700 (32 GB), 6 Dec 2026. Desktop and other programs already used about
  9.6-9.9 GB of the card.
- Thinking off, temperature 0, 32K context, `--vram-reserve-mib 3072`.
- "Chat" and "agent" are decode speeds from upstream's `terminal/tools/strata_bench.py --runs 3` (median).
  "Code" (a Python function) and "prose" (a text answer) are 3 runs each, up to 700 tokens, tokens per second after
  the first token. "4K / 16K prompt" is prompt reading from the same `strata_bench.py` run.
- The model files were already in RAM (page cache). Experts that are not on the card came from RAM.

| Config | MTP | Engine VRAM | Chat tok/s | Agent tok/s | Code tok/s | Prose tok/s | 4K / 16K prompt tok/s |
|---|---|---|---|---|---|---|---|
| ISTA IQ2_S, all experts | on | 13.6 GiB | **128.9** | **134.2** | **154.0** | **131.5** | 2,447 / 2,625 |
| ISTA IQ2_S, all experts | off | 12.9 GiB | 85.9 | 85.7 | 90.0 | 85.7 | 3,032 / 3,219 |
| ISTA IQ3_XXS, all experts | on | 15.6 GiB | **120.5** | **124.6** | **143.5** | **122.4** | 2,423 / 2,599 |
| ISTA IQ3_XXS, all experts | off | 14.8 GiB | 84.6 | 83.5 | 85.6 | 84.1 | 3,043 / 3,188 |
| ISTA IQ2_S, budget 1024 | on | 5.4 GiB | **90.0** | **99.1** | **109.0** | **94.7** | 1,910 / 2,070 |
| ISTA IQ2_S, budget 1024 | off | 4.7 GiB | 67.0 | 68.3 | 69.7 | 69.0 | 2,719 / 2,826 |

"off" = the same config without `--mtp` and with `--spec 2` (upstream's setting without MTP).

What MTP did here:

- Writing got 1.4-1.7 times faster (IQ2_S 1.5-1.7, IQ3_XXS 1.4-1.7). 76-78% of the drafted tokens were accepted.
- It costs about 0.7 GB of VRAM, and prompt reading gets 18-20% slower (27-30% at the 1024 budget).
- With all experts on the card, the text was byte-identical with MTP on and off (temperature 0, 6 prompts), and a
  48-question exact-answer check scored 38 of 48 both ways. With a partial expert cache (budget 1024) the text can
  differ from one ask to the next even without MTP, so that check does not apply there.
- `--spec 2` was about 6% slower and `--spec 4` about 5% slower on chat than `--spec 3`.
- Unsloth's Q8_0 drafter with the ISTA IQ2_S model accepted the same 78% and was 1-3% faster (within the noise), for
  about 0.4 GB more VRAM. ISTA's own drafter needs no extra download, so the route 3 examples use it.

ISTA-DASLab's own numbers (model card of 6 Dec 2026, five benchmarks at reasoning effort xhigh): IQ2_S keeps 95.3% and
IQ3_XXS 100.2% of the full model's task average. ISTA calls the 1.4-point gap between IQ3_XXS and IQ3_S noise; the
0.17-point lead of IQ3_XXS over the full model is smaller still, so IQ3_XXS is level with it, not better.

### Speed (route 2)

Unsloth UD-Q4_K_S with its MTP sidecar, on the same build, card, day, tools and settings as route 3. Two things differ:

- All experts did not fit beside the other programs on our card, so these are fixed budgets (`route2-q4_k_s-15gb`
  and `route2-q4_k_s-small`). Route 3 above had all experts on the card, so the two tables do not compare directly.
- RAM: the engine asks for about 22 GiB of free RAM for its copy of the experts (its own log line: 18 GiB of experts
  plus 4 GiB). Our test server had a 20 GiB memory limit, so the engine kept what fitted in RAM and read the rest from
  the SSD. At budget 5632 all experts that were not on the card were in RAM (9.6 GiB). At budget 1024, 13.9 GiB were
  in RAM and about 2.3 GiB came from the SSD while it ran. A PC with more free RAM may be faster at budget 1024 (not
  measured).

| Config | MTP | Engine VRAM | Chat tok/s | Agent tok/s | Code tok/s | Prose tok/s | 4K / 16K prompt tok/s |
|---|---|---|---|---|---|---|---|
| Q4_K_S, budget 5632 | on | 15.2 GiB | **86.4** | **94.9** | **107.5** | **102.6** | 3,637 / 3,744 |
| Q4_K_S, budget 5632 | off | 14.0 GiB | 57.0 | 64.9 | 65.6 | 65.0 | 2,789 / 2,634 |
| Q4_K_S, budget 1024 | on | 7.0 GiB | **34.1** | **37.3** | **39.8** | **37.8** | 1,206 / 1,541 |
| Q4_K_S, budget 1024 | off | 5.9 GiB | 28.9 | 28.0 | 28.8 | 28.7 | 1,265 / 1,610 |

What MTP did here:

- Writing got 1.5-1.6 times faster at budget 5632 and 1.2-1.4 times faster at budget 1024. 76% of the drafted
  tokens were accepted.
- Unsloth's Q8_0 drafter costs about 1.1 GiB of VRAM (1,146-1,179 MiB).
- Prompt reading was 4-5% slower with MTP at budget 1024. At budget 5632 it was faster with MTP; we cannot explain
  that. The run without MTP was the first of the series (a colder start is our guess, not checked).
- With only part of the experts on the card the text can differ from one ask to the next even without MTP (2 of 6
  prompts repeated byte for byte without MTP), so the byte-identical check does not apply here. With all experts on
  the card we could not run route 2.

## Is MTP working? Other checks

- The engine log line `strata mtp: draft layer loaded (native Q4_K/Q4_K)` (ISTA) or `(native Q8_0/Q8_0)` (Unsloth).
- `curl -s http://127.0.0.1:8095/metrics` has `drafts_offered` and `drafts_accepted` totals. Without `--mtp` these
  count n-gram lookup drafts instead.
- With `--spec` below 2 the engine ignores `--mtp` and says so in the log.

## Windows and NVIDIA: not tested by us

**Windows.** We have not run this build on Windows. Upstream Strata's Windows packages run Qwen4 with upstream's
engine (route 1). Upstream says its Windows packages for RX 9000 and RX 6000 cards are build-tested only
([v0.2.28](https://github.com/Niko1221/Strata/releases/tag/v0.2.28)). WSL2 with Ubuntu and the Linux steps above is
another option. Not tested by us.

**NVIDIA.** We have not built or run this branch with CUDA. Upstream's CUDA build for Qwen4 (docs/QWEN4_35B.md), for an
RTX 30 card:

```bash
cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite --target strata -j8
```

Then, in the config: remove `"backend"` and `"lib_dirs"`. Commit 1 (#7896) was tested on CUDA by its author.

## Notes

- If the engine stops at the start with `LLVM ERROR: IO failure on output stream` (for example "Disk quota
  exceeded"), the temporary folder is full. The engine writes temporary files while it starts. Free some space in
  `/tmp`, or start it with `TMPDIR=<a folder with free space> tools/qwen4/start.sh ...`. We saw this once on our
  machine.
- A hand-built engine has no hipBLASLt tuning table, so prompt reading uses plain hipBLAS (upstream's
  docs/AMD_HIP.md). Our measured build had none either.
- Upstream's own Qwen4 page is `docs/QWEN4_35B.md` (3x Tesla V100). Its MTP section uses
  `terminal/tools/mtp_qwen4_rt.py` and `--spec 4`. That tool cannot read ISTA's Q4_K draft layer; this file uses the
  newer `terminal/tools/qwen4_mtp_rt.py` for both routes.

## Licences

- This repository is MIT-licensed, like upstream Strata (`LICENSE`: Copyright (c) 2026 Niko1221 and the Strata
  contributors). The changes in this branch are under the same licence. Code in `engine/third_party/` keeps its own
  licence files. See `NOTICE`.
- No model weights are in this repository. The files the steps download are Apache-2.0:
  [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Qwen team),
  [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (Unsloth) and
  [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
  (ISTA-DASLab). Check each model card for the current terms.

## Credits

- Strata: Niko1221 and the Strata contributors. The tools and the server used here are upstream's.
- The IQ2 down kernel entries: cobra91 (upstream pull request #7896).
- Qwen4-35B-A3B and its MTP layer: the Qwen team.
- GGUF files: Unsloth (UD-Q4_K_S, MTP sidecar) and ISTA-DASLab (GSQ-RCO quantization).
- ggml and llama.cpp's `gguf-py` (vendored in `engine/third_party/`): Georgi Gerganov and the ggml and llama.cpp
  contributors.
