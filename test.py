import math

log2X = math.log2(100000)
log2_3 = math.log2(3)
D1 = 0.0
first = log2_3 - 1.5          # 3*sqrt(2)/4
D4 = 2.0 - log2_3             # 4/3
D2 = 0.5                      # sqrt(2)
D5 = log2_3 - 1.0             # 3/2
last = 2.5 - log2_3           # 4*sqrt(2)/3
D3 = 0.25                     # sqrt(sqrt(2))
G_mid = D2 + D3               # sqrt(2)*sqrt(sqrt(2)) = 2^(3/4) = 0.75

def blue_activation(f):
    if f < first:
        return 1.0 - (5.0/6.0) / first * f
    elif f < D4:
        return 1.0/6.0 + (2.0/3.0) / (D4 - first) * (f - first)
    elif f < D2:
        return 5.0/6.0 + (-5.0/6.0) / (D2 - D4) * (f - D4)
    elif f < D5:
        return (11.0/12.0) / (D5 - D2) * (f - D2)
    elif f < last:
        return 11.0/12.0 + (-5.0/6.0) / (last - D5) * (f - D5)
    else:
        return 1.0/12.0 + (11.0/12.0) / (1.0 - last) * (f - last)


def red_activation(f):
    return blue_activation((f - 0.5) % 1.0)


def green_activation(f):
    if D3 <= f < G_mid:
        return 1.0 - (f - D3) / (G_mid - D3)
    elif f < D3:
        return (f + 1.0 - G_mid) / (D3 + 1.0 - G_mid)
    else:
        return (f - G_mid) / (D3 + 1.0 - G_mid)


def real_number_color(value):
    """Return (r,g,b) activation for any positive real number."""
    f = math.log2(value)
    f = f - math.floor(f)
    return (red_activation(f), green_activation(f), blue_activation(f))

def numberlist(values):
    final = []
    res = []
    for i in values:
        for i in real_number_color(i):
            res.append(i * 255)
        final.append(res)
        res = []
    return final


print(numberlist([4/3, 1, 3/2, 9/4, 27/16, 81/64]))