# luau-llama.cpp

Luau bindings for [llama.cpp](https://github.com/ggml-org/llama.cpp), powered by
[zune](https://github.com/Scythe-Technology/zune).

https://github.com/user-attachments/assets/320db9d1-e027-47be-90b0-48c57ad860cf

## Requirements

- `zune 0.6+`
- System `llama.cpp` shared libraries (`libllama`, `libggml`, `libggml-base`)

## Quick Start

Add this to your project `package.luau`:

```luau
local llama = b.dependency({
    url = "git+https://github.com/Scythe-Technology/luau-llama.cpp#<commit>",
})

b.bind({
    luau = {
        aliases = {
            llama = llama:path("src"),
            -- ... rest of your aliases
        },
    },
})
```

Then run:

```sh
zune package install
```

> If you ship your own `llama.cpp` binaries (e.g. a custom CUDA build in `./bin`) instead of a system install, pass `options = { system = false }` to `b.dependency(...)`. When bundling a standalone executable with `b.bundle(...)`, include the library scripts with `app.addScript(llama:get("root"))`.

## Installing llama.cpp

The package looks for `libllama.so`, `libllama.dylib`, or `llama.dll` (alongside `ggml` and `ggml-base`).

### Linux

#### Arch Linux (AUR)
```sh
yay -S llama.cpp
# or GPU variants: llama.cpp-cuda / llama.cpp-vulkan / llama.cpp-hip
```

#### Nix
```sh
nix profile install nixpkgs#llama-cpp
```

#### Other Linux distros (build from source)
```sh
git clone https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DBUILD_SHARED_LIBS=ON
cmake --build llama.cpp/build -j
sudo cmake --install llama.cpp/build
sudo ldconfig
```

### macOS

```sh
brew install llama.cpp
```

### Windows

```powershell
winget install ggml.llamacpp
# or
scoop install llama.cpp
```

Prebuilt CPU/CUDA/Vulkan/Metal archives are also available on the [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) page (point `LLAMA_LIB_DIR` or `llama.init(dir)` to the extracted folder).

## Usage

```luau
--!strict
local llama = require("@llama")

llama.setLogLevel("warn") -- "none" | "error" | "warn" | "info" | "debug" (or llama.setLogCallback(fn))
llama.init() -- uses system library, or pass a custom dir / set LLAMA_LIB_DIR

local model = llama.loadModel("./model.gguf", { n_gpu_layers = 99 })
local ctx = model:createContext({ n_ctx = 8192, flash_attn = "on" })

local prompt = llama.formatChatML({
    { role = "user", content = "Say hello from Luau." },
}, false)

local res = ctx:generate(prompt, {
    max_tokens = 128,
    sampler = { temperature = 0.7, top_k = 40, top_p = 0.9 },
    on_token = function(piece: string)
        zune.io.stdout:write(piece)
        return true
    end,
})

ctx:free()
model:free()
llama.shutdown()
```

---

[**Luau**](https://luau.org) is a trademark of Roblox Corporation.
This is an independent project and is not affiliated with or endorsed by
Roblox or the Luau team.
