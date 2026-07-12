# Define the given constants as lists of 32-bit limbs (little-endian)
modulus_list = [0x0000008b, 0xf49d0000, 0x70000082, 0xe6913e68, 0xeaf0a437, 0x160cf8ae, 0x5667a8f8, 0x98a116c2,
                0x73ebff2e, 0x71dcd3dc, 0x12f9fd90, 0x8689c8ed, 0x25b42304, 0x03cebaff, 0xe584e919, 0x707ba638,
                0x8087be41, 0x528275ef, 0x81d14688, 0xb926186a, 0x04faff3e, 0xd187c940, 0xfb83ce0a, 0x0122e824]

m_list = [0x2507e899, 0x11629ccd, 0x2e4424dd, 0xab1eef5b, 0x481d2cfa, 0xb82146a9,
          0x34e4227b, 0xf3182afa, 0xbeb25621, 0xf615fdb5, 0xccc261d6, 0xc4d8988c,
          0xaaf4fab0, 0x3590d652, 0x2ab9ff30, 0x9c5d0a04, 0x6ec3f460, 0xf6e8534f,
          0x88075ab4, 0xe8d78b06, 0x6f3fc8fe, 0xa8d3675b, 0x7bc5cd4b, 0x03852086]

bit_count = 761

num_limbs = 24

# Function to convert a list of limbs (32-bit each, little-endian) to a big integer
def limbs_to_int(limbs):
    res = 0
    for i, limb in enumerate(limbs):
        res += limb << (32 * i)
    return res

# Function to convert a big integer back to a list of 32-bit limbs (little-endian)
def int_to_limbs(n, num_limbs, limb_bits=32):
    limbs = []
    mask = (1 << limb_bits) - 1
    for _ in range(num_limbs):
        limbs.append(n & mask)
        n >>= limb_bits
    return limbs

# Convert modulus and m to integers
modulus = limbs_to_int(modulus_list)
m = limbs_to_int(m_list)

# Compute r = 2^(2 * bit_count)
r = 1 << (2 * bit_count)

# Compute floor(r / modulus)
floor_val = r // modulus

# Verify if m equals floor_val
is_valid = m == floor_val
print(f"Is m equal to floor(2^{2 * bit_count} / modulus)? {is_valid}")

# Compute r mod modulus
mod_val = r % modulus
print(f"2^{2 * bit_count} mod modulus (decimal): {mod_val}")

# Convert mod_val back to hex limbs for easier comparison
mod_limbs = int_to_limbs(mod_val, num_limbs + 1)
print(f"2^{2 * bit_count} mod modulus (as hex limbs): {[f'0x{limb:08x}' for limb in mod_limbs]}")