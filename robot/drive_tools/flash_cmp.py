import sys, hashlib, json
img = open(sys.argv[1], "rb").read(); fw = open(sys.argv[2], "rb").read()
sizes = [16] * 4 + [64] + [128] * 7
a = 0
for i, k in enumerate(sizes):
    d = img[a:a + k * 1024]; used = len(d.rstrip(b"\xff"))
    print("sector %2d 0x%08X %3dK used %6d  md5 %s" % (i, 0x08000000 + a, k, used, hashlib.md5(d).hexdigest()[:8]))
    a += k * 1024
same = img[:len(fw)] == fw
print("firmware area equals CustomFirmware.bin:", same)
if not same:
    diff = [i for i, (x, y) in enumerate(zip(img[:len(fw)], fw)) if x != y]
    print("differing bytes %d of %d, first 0x%08X last 0x%08X" % (len(diff), len(fw), 0x08000000 + diff[0], 0x08000000 + diff[-1]))
    print("device vectors: sp 0x%08X pc 0x%08X" % (int.from_bytes(img[0:4], "little"), int.from_bytes(img[4:8], "little")))
print("after the firmware (up to sector 6 start): non-FF bytes", sum(1 for b in img[len(fw):0x40000] if b != 0xff))
