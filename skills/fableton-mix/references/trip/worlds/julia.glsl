// A Julia set whose seed circles with the bass, coloured by distance to the set (smooth at any zoom): a crisp
// glowing edge, a wide halo, and the inside lit by a ring orbit-trap that flares on the hats and the ear candy.
// mode 0: the plain set, turning; mode 1: folded into a four-way mirror before iterating.
vec3 scene(vec2 uv, vec2 p) {
    float zoom = 1.3 - 0.12 * uKick - 0.1 * sin(uFlow * 0.07);
    vec2 z = p * rot(uFlow * 0.03) * zoom;
    if (uMode > 0.5) z = abs(z) - vec2(0.15 + 0.05 * sin(uFlow * 0.05));
    float ang = uFlow * 0.06 + 0.25 * uBass;
    vec2 c = (uMode < 0.5 ? 0.7885 : 0.7454) * vec2(cos(ang), sin(ang));
    vec2 dz = vec2(1.0, 0.0);
    float trap = 1e9;
    bool escaped = false;
    for (int i = 0; i < 160; i++) {
        dz = 2.0 * cmul(z, dz);
        z = cmul(z, z) + c;
        trap = min(trap, abs(length(z) - 0.5 - 0.3 * uSnare));
        if (dot(z, z) > 1e4) { escaped = true; break; }
    }
    float px = 2.0 * zoom / uRes.y;
    if (!escaped) return pal(trap * 2.0 + uHue + 0.5) * (0.08 + 0.9 * exp(-trap * 12.0) * (0.3 + uHat + uVoxHit));
    float r = length(z);
    float de = 0.5 * r * log(r) / max(length(dz), 1e-9);
    float edge = exp(-de / px * 0.45);
    float halo = exp(-de * 7.0);
    vec3 col = pal(log(de + 1e-6) * 0.09 + uHue * 0.3 + uFlow * 0.02) * (0.08 + 0.55 * halo + 0.8 * edge);
    col += pal(uHue + 0.6) * halo * halo * 0.4 * (0.4 + uKick);
    return col;
}
