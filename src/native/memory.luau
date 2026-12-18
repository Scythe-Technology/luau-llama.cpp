--!strict
--!optimize 2

local c = zune.c

export type CPointer = typeof(c.null())

local NULL_PTR: CPointer = c.null()

local memory = {}

memory.NULL = NULL_PTR

function memory.isNull(ptr: CPointer?): boolean
    return ptr == nil or ptr == NULL_PTR
end

function memory.readCString(ptr: CPointer?): string?
    if ptr == nil or ptr == NULL_PTR then
        return nil
    end
    local buf: buffer = (ptr :: any):span()
    local len: number = buffer.len(buf)
    if len <= 1 then
        return ""
    end
    return buffer.readstring(buf, 0, len - 1)
end

function memory.allocCString(str: string): CPointer
    local src: buffer = buffer.fromstring(str .. "\0")
    local len: number = buffer.len(src)
    local ptr: CPointer = c.alloc(len, 1)
    ptr:write(0, src, 0, len)
    return ptr
end

function memory.writePtrToBuf(buf: buffer, offset: number, ptr: CPointer): ()
    local addr: buffer = ptr:address()
    buffer.copy(buf, offset, addr, 0, buffer.len(addr))
end

function memory.readU64Number(buf: buffer): number
    local lo: number = buffer.readu32(buf, 0)
    local hi: number = buffer.readu32(buf, 4)
    return hi * 4294967296 + lo
end

return memory
