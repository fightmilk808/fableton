// A hyperbolic tiling in the Poincare disc, sliding under a Mobius drift; alternate tiles flash on the kick.
// mode 0: {7,3}; mode 1: {5,4}.
vec3 scene(vec2 uv, vec2 p) {
    float P = uMode < 0.5 ? 7.0 : 5.0, Q = uMode < 0.5 ? 3.0 : 4.0;
    float disc = 1.05 + 0.04 * uKick;
    vec2 z = p / disc;
    float rr = dot(z, z);
    if (rr >= 1.0) return pal(uHue + 0.5) * 0.25 * exp(-(sqrt(rr) - 1.0) * 5.0) * (0.4 + uBass);
    vec2 b = 0.4 * vec2(cos(uFlow * 0.07), sin(uFlow * 0.05)) * (0.6 + 0.4 * uBass);
    z = cdiv(z - b, vec2(1.0, 0.0) - cmul(vec2(b.x, -b.y), z));
    z *= rot(uFlow * 0.05);
    float cq = cos(PI / Q), sp = sin(PI / P);
    float den = sqrt(cq * cq - sp * sp);
    vec2 cc = vec2(cq / den, 0.0);
    float cr = sp / den, sect = TAU / P;
    float flips = 0.0, depth = 0.0;
    for (int i = 0; i < 48; i++) {
        float a = atan(z.y, z.x);
        float k = floor(a / sect + 0.5);
        a -= k * sect;
        z = length(z) * vec2(cos(a), sin(a));
        if (z.y < 0.0) { z.y = -z.y; flips += 1.0; }
        vec2 d = z - cc;
        float dd = dot(d, d);
        if (dd < cr * cr) { z = cc + d * (cr * cr / dd); flips += 1.0; depth += 1.0; } else break;
    }
    float edge = abs(length(z - cc) - cr) / max(1.0 - rr, 0.02);
    float par = mod(flips, 2.0);
    vec3 col = pal(depth * 0.11 + par * 0.5 + uHue) * (0.25 + 0.5 * par + 0.9 * uKick * mod(par + floor(uBeatN), 2.0));
    col += pal(uHue + 0.6) * exp(-edge * 25.0) * (0.6 + 1.4 * uSnare);
    col *= smoothstep(1.0, 0.9, rr);
    return col;
}
