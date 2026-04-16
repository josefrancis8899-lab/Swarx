# raga_engine.py

def detect_raga(swara_dist):

    # Use .get() with default 0 to avoid KeyError on missing swaras
    sa  = swara_dist.get("Sa",  0)
    re  = swara_dist.get("Re",  0)
    ga  = swara_dist.get("Ga",  0)
    ma  = swara_dist.get("Ma",  0)
    pa  = swara_dist.get("Pa",  0)
    dha = swara_dist.get("Dha", 0)
    ni  = swara_dist.get("Ni",  0)

    if sa > 20 and ga > 10 and ni > 5:
        return "Yaman (suggested)"

    if sa > 20 and re > 10 and pa > 10:
        return "Bilawal (suggested)"

    if sa > 20 and ga > 15 and dha > 10:
        return "Kafi (suggested)"

    return "Unknown Raga"
