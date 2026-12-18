--!strict
local pkg = require("@zune/package")

return {
    name = "luau-llama-cpp",
    version = "0.1.0",
    build = function(b: pkg.Build)
        local system = b.option("system", "check for system-installed llama.cpp library")
        if system == nil then
            system = true
        end

        if system then
            local lib = b.findSystemLibrary("llama")
            if not lib then
                -- TODO: attempt prebuilt download
                -- TODO: compile fallback
                error(
                    "llama.cpp (libllama) not found, install it with your system package manager or pass options = { system = false }",
                    0
                )
            end
            b.export("lib", lib)
        end

        local self = b.self()
        b.export("root", self:glob("src/**/*.luau"))

        b.bind({
            luau = {
                aliases = {
                    llama = self:path("src"),
                    zune = b.std(),
                },
                languagemode = "strict",
            },
        })
    end,
    paths = { "src", "README.md", "LICENSE", "LLAMA-LICENSE" },
}
