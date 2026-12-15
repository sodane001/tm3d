"""札幌の広葉樹。撮影日から色を補間する。開花予測ではなく、季節を見分けるための演出。"""
from functools import lru_cache


def _fade(a, b, t):
    x = min(1., max(0., (t-a)/(b-a)))
    return x*x*(3.-2.*x)


@lru_cache(maxsize=128)
def leaf_cycle(day):
    """新緑、紅葉、落葉、春の花の強さ。月と日を用いて閏年のずれを避ける。"""
    t = day.month*31+day.day
    spring = _fade(4*31+18, 5*31+18, t)*(1.-_fade(5*31+22, 6*31+29, t))
    autumn = _fade(9*31+26, 10*31+27, t)*(1.-_fade(11*31+2, 11*31+23, t))
    bare = 1.-_fade(4*31+16, 5*31+12, t)+_fade(10*31+31, 11*31+24, t)
    bloom = _fade(4*31+22, 5*31+2, t)*(1.-_fade(5*31+4, 5*31+15, t))
    return spring,autumn,bare,bloom


def calendar(r):
    spring, autumn, bare, bloom = leaf_cycle(r.sky_date)
    # 「冬の木」が無効なら、日付を冬にしても落葉させない。
    if r.snow_opts["trees"]:
        bare = max(bare, r.wx["cover"])
    else:
        bare = 0.
    return spring,autumn,bare,bloom


# 樹冠の色比は近景、遠景、ガラスの反射用の木で共通。針葉樹には適用しない。
LEAVES = """
uniform vec4 uSeason;
vec3 seasonTint(vec3 leaf, float detail) {
    float ratio = leaf.r/max(.001,leaf.g);
    float b = leaf.b/max(.001,leaf.g);
    float amber = smoothstep(.676,.769,ratio+.042*detail);
    vec3 russet = mix(vec3(1.63,.227,.121),vec3(1.74,.49,.12),smoothstep(.425,.563,b));
    vec3 ochre = mix(vec3(1.803,.9,.113),vec3(1.855,1.415,.235),amber);
    vec3 autumn = mix(russet,ochre,smoothstep(.64,.739,ratio+.051*detail));
    autumn = mix(autumn,vec3(1.852,.253,.113),smoothstep(.525,.575,b));
    float early = 1.-smoothstep(.49,.538,b);
    float amount = smoothstep(.0,1.,uSeason.y*(.958+.31*early+.17*detail));
    vec3 c = mix(leaf,leaf.g*autumn,amount);
    c = mix(c,leaf*vec3(1.39,1.187,1.07),uSeason.x);
    // 一部の淡色の樹冠に、葉よりも明るい花の房を残す。
    float flower = smoothstep(.701,.742,ratio)*(1.-smoothstep(.454,.495,b));
    return mix(c,leaf.g*vec3(2.35,1.55,1.72),uSeason.w*flower*(.945+.05*detail));
}
"""
