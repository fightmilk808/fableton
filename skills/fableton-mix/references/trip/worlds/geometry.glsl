// Sacred-geometry line art on black: a flower of life, nested polygons and a ring thrown out on every beat.
// Lines flash on the hats and snares, so a sparse beat stays sparse. mode 0: flower of life; mode 1: Metatron's cube.
float circ(vec2 p, vec2 c, float r) { return abs(length(p - c) - r); }
float poly(vec2 p, float n, float r) {
    float a = atan(p.x, p.y) + PI, s = TAU / n;
    return abs(cos(floor(0.5 + a / s) * s - a) * length(p) - r);
}
float seg(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    return length(pa - ba * clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0));
}
vec3 scene(vec2 uv, vec2 p) {
    float R = 0.16 + 0.015 * uBass;
    vec2 q = p * rot(uFlow * 0.03);
    vec2 cs[13];
    cs[0] = vec2(0.0);
    for (int i = 0; i < 6; i++) {
        float a = float(i) * TAU / 6.0;
        cs[1 + i] = R * vec2(cos(a), sin(a));
        cs[7 + i] = 2.0 * R * vec2(cos(a), sin(a));
    }
    float d = 1e9;
    if (uMode < 0.5) {
        for (int i = 0; i < 13; i++) d = min(d, circ(q, cs[i], R));
        d = min(d, circ(q, vec2(0.0), 3.0 * R));
    } else {
        for (int i = 0; i < 13; i++) d = min(d, circ(q, cs[i], R * 0.5));
        for (int i = 0; i < 13; i++)
            for (int j = i + 1; j < 13; j++) d = min(d, seg(q, cs[i], cs[j]));
    }
    float lit = 0.3 + 1.6 * uHat + 1.2 * uSnare;
    vec3 col = pal(uHue + length(q)) * exp(-d * 260.0) * lit;
    for (int k = 0; k < 4; k++) {
        float fk = float(k);
        vec2 pk = q * rot(uFlow * 0.07 * (fk + 1.0) * (mod(fk, 2.0) * 2.0 - 1.0));
        float pd = poly(pk, 3.0 + fk, 0.55 + fk * 0.14);
        col += pal(uHue + 0.2 * fk + 0.5) * exp(-pd * 200.0) * (0.25 + 0.9 * spec(0.1 + 0.2 * fk));
    }
    float ring = fract(uBeatN);
    col += pal(uHue + 0.7) * exp(-abs(length(q) - ring * 1.4) * 120.0) * (1.0 - ring) * (0.6 + uKick);
    col += pal(uHue) * exp(-length(q) * 14.0) * uKick;
    return col;
}
