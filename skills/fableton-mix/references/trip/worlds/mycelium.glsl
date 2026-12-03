// Domain-warped noise folded through a kaleidoscope: glowing mycelium veins that breathe with the bass.
// mode 0: six-fold; mode 1: nine-fold, tighter, veins drawn as double lines.
vec3 scene(vec2 uv, vec2 p) {
    float r = length(p);
    float n = uMode < 0.5 ? 6.0 : 9.0;
    vec2 q = kaleido(p * rot(uFlow * 0.04), n);
    q *= (uMode < 0.5 ? 1.5 : 2.1) - 0.22 * uKick;
    float f = uFlow * 0.12;
    vec2 w1 = vec2(fbm(q * 1.6 + vec2(0.0, f)), fbm(q * 1.6 + vec2(5.2, 1.3 - f)));
    vec2 w2 = vec2(fbm(q * 1.6 + 3.0 * w1 + vec2(1.7, 9.2) + 0.3 * f),
                   fbm(q * 1.6 + 3.0 * w1 + vec2(8.3, 2.8) - 0.2 * f));
    float v = fbm(q * 1.6 + (2.2 + 2.4 * uBass) * w2);
    vec3 col = pal(v * 1.3 + 0.5 * length(w2) + uHue * 0.25 + r * 0.15);
    col *= 0.2 + 1.7 * v * v;
    float d = abs(v - 0.52);
    if (uMode > 0.5) d = abs(d - 0.035);
    float vein = exp(-d * (70.0 - 35.0 * uSnare));
    col += pal(v + 0.45) * vein * (0.45 + 1.3 * uSnare + 0.6 * uHat);
    col += pal(0.1 + uHue) * 1.1 * uKick * exp(-r * 2.5);
    return col;
}
