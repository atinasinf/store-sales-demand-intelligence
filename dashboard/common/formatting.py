def number(value, digits=2):
    return f"{value:,.{digits}f}".translate(str.maketrans(".,", ",."))


def compact(value):
    for scale, unit in [(1e9, "tỷ"), (1e6, "triệu")]:
        if abs(value) >= scale:
            return f"{number(value / scale)} {unit}"
    return number(value)
