import ctypes
import os
import struct


def virtual_to_physical(virtual_address: int) -> int:
    page_size = os.sysconf("SC_PAGE_SIZE")
    virtual_page_number = virtual_address // page_size
    offset_inside_page = virtual_address % page_size

    pagemap_offset = virtual_page_number * 8

    with open("/proc/self/pagemap", "rb") as pagemap:
        pagemap.seek(pagemap_offset)
        entry_bytes = pagemap.read(8)

    if len(entry_bytes) != 8:
        raise RuntimeError("Could not read the pagemap entry")

    entry = struct.unpack("Q", entry_bytes)[0]

    present = (entry >> 63) & 1
    swapped = (entry >> 62) & 1

    if not present:
        if swapped:
            raise RuntimeError("The page is currently swapped out")
        raise RuntimeError("The virtual address is not mapped to RAM")

    # Bits 0–54 contain the physical page-frame number.
    pfn = entry & ((1 << 55) - 1)

    if pfn == 0:
        raise PermissionError(
            "PFN is zero. Run with sufficient privileges, usually sudo."
        )

    physical_address = pfn * page_size + offset_inside_page
    return physical_address


# # Allocate a ctypes integer so its address is unambiguous.
# value = ctypes.c_uint64(12345)

# virtual_address = ctypes.addressof(value)

# print(f"Value:            {value.value}")
# print(f"Virtual address:  0x{virtual_address:x}")

# # Force the page to be accessed before reading pagemap.
# value.value += 1

# physical_address = virtual_to_physical(virtual_address)
# print(f"Physical address: 0x{physical_address:x}")