// Six rings of petals, each ring sized by its own band of the spectrum and turning against its neighbours.
// mode 0: twelve petals; mode 1: sixteen petals with the rings breathing on the bass.
vec3 scene(vec2 uv, vec2 p) {
    float r = length(p), a = atan(p.y, p.x);
    float petals = uMode < 0.5 ? 12.0 : 16.0;
    vec3 col = pal(uHue + r * 0.3) * 0.05 * fbm(p * 3.0 + uFlow * 0.05);
    for (int k = 0; k < 6; k++) {
        float fk = float(k);
        float rr = 0.14 + fk * 0.16 + (uMode > 0.5 ? 0.04 * uBass * sin(fk + uFlow * 0.2) : 0.0);
        float dir = mod(fk, 2.0) * 2.0 - 1.0;
        float aa = a + dir * uFlow * 0.05 * (1.0 + fk * 0.3);
        float s = abs(fract(aa / TAU * petals * (1.0 + floor(fk / 2.0)) + 0.5) - 0.5) * 2.0;
        float sp = spec(0.04 + fk * 0.16);
        float edge = rr + (0.05 + 0.13 * sp) * (1.0 - s * s);
        float d = abs(r - edge);
        col += pal(fk * 0.15 + uHue + sp * 0.3) * exp(-d * 90.0) * (0.5 + 1.6 * sp);
        col += pal(fk * 0.15 + 0.5) * 0.14 * smoothstep(edge, edge - 0.03, r) * smoothstep(rr - 0.16, rr, r);
    }
    col += pal(uHue + 0.1) * exp(-r * 9.0) * (0.5 + 2.0 * uKick);
    return col;
}
