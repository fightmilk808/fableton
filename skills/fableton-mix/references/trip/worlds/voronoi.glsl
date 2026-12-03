// Living cells with glowing walls; walls flare on the snare, cells blink on the hats.
// mode 0: one warped layer; mode 1: two layers in parallax at different scales.
vec3 vor(vec2 x, float t) {
    vec2 n = floor(x), f = fract(x);
    float f1 = 8.0, f2 = 8.0;
    vec2 id = vec2(0.0);
    for (int j = -1; j <= 1; j++)
        for (int i = -1; i <= 1; i++) {
            vec2 g = vec2(float(i), float(j));
            vec2 o = 0.5 + 0.45 * sin(t + TAU * hash22(n + g));
            vec2 r = g + o - f;
            float d = dot(r, r);
            if (d < f1) { f2 = f1; f1 = d; id = n + g; } else if (d < f2) f2 = d;
        }
    return vec3(sqrt(f1), sqrt(f2) - sqrt(f1), hash12(id));
}
vec3 layer(vec2 q, float sc, float t, float k) {
    vec3 v = vor(q * sc, t);
    float wall = exp(-v.y * (26.0 - 10.0 * uSnare));
    float blink = step(0.82, fract(v.z * 13.0 + floor(uBeatN * 2.0) * 0.37)) * uHat;
    vec3 col = pal(v.z * 0.7 + uHue + k) * (0.12 + 0.45 * smoothstep(0.6, 0.0, v.x) + 1.4 * blink);
    col += pal(v.z + 0.5 + k) * wall * (0.5 + 1.8 * uSnare + 0.4 * uKick);
    return col;
}
vec3 scene(vec2 uv, vec2 p) {
    vec2 q = p * rot(uFlow * 0.02);
    q += 0.25 * vec2(fbm(q * 1.5 + uFlow * 0.05), fbm(q * 1.5 - uFlow * 0.05 + 7.0)) * (1.0 + uBass);
    float sc = 3.5 + 1.2 * sin(uFlow * 0.05) - 0.4 * uKick;
    vec3 col = layer(q, sc, uFlow * 0.8, 0.0);
    if (uMode > 0.5) col = col * 0.7 + layer(q * rot(0.6) + uFlow * 0.03, sc * 0.45, uFlow * 0.5, 0.33) * 0.6;
    return col;
}
