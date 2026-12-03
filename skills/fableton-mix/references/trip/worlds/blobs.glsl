// A lava lamp: ten blobs wandering on slow orbits, drawn as nested shells; the shells tighten with the bass.
// mode 0: free; mode 1: mirrored left to right.
vec3 scene(vec2 uv, vec2 p) {
    vec2 q = uMode < 0.5 ? p : vec2(abs(p.x), p.y);
    float f = 0.0;
    for (int i = 0; i < 10; i++) {
        float fi = float(i);
        vec2 c = 0.8 * vec2(1.5 * sin(uFlow * 0.11 * (1.0 + fi * 0.13) + fi * 2.1),
                            cos(uFlow * 0.09 * (1.0 + fi * 0.11) + fi * 1.7));
        float rad = 0.1 + 0.06 * hash12(vec2(fi, 3.0)) + 0.04 * uBass;
        f += rad * rad / max(dot(q - c, q - c), 1e-4);
    }
    float x = f * (5.0 + 3.0 * uBass) - uFlow * 0.3;
    float shell = exp(-abs(fract(x) - 0.5) * 18.0) * smoothstep(0.15, 0.4, f);
    vec3 col = pal(log(f + 1.0) * 0.8 + uHue) * smoothstep(0.6, 1.4, f) * (0.6 + 0.8 * uKick);
    col += pal(floor(x) * 0.09 + uHue + 0.5) * shell * (0.4 + 1.2 * uSnare);
    col += pal(uHue + 0.3) * 0.05 * fbm(p * 4.0 + uFlow * 0.1);
    return col;
}
