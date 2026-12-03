// Flying down a brick tunnel whose seams light up on the kick.
// mode 0: ten segments and a rotating siren beam that swaps sides on the beat; mode 1: six segments, twisting.
vec3 scene(vec2 uv, vec2 p) {
    float r = length(p) + 1e-3;
    float a = atan(p.y, p.x);
    float z = 0.42 / r + uFlow * 0.8;
    float seg = uMode < 0.5 ? 10.0 : 6.0;
    float twist = uMode < 0.5 ? 0.0 : 0.25 * z;
    vec2 t = vec2(a / TAU * seg + 0.15 * sin(z * 0.7 + uFlow * 0.2) + twist, z);
    float tw = fbm(t * vec2(1.0, 0.8) + vec2(0.0, uFlow * 0.1));
    vec2 g = abs(fract(t + vec2(0.5 * floor(t.y), 0.0)) - 0.5);
    float edge = min(g.x, g.y);
    float line = exp(-edge * (30.0 - 14.0 * uKick));
    vec3 col = pal(floor(t.y) * 0.13 + tw * 0.6 + uHue * 0.3) * (0.2 + 0.9 * tw);
    col += pal(z * 0.05 + 0.5) * line * (0.45 + 2.2 * uKick + 0.6 * uSnare);
    float pulse = exp(-abs(fract(z * 0.25 - uBeatN * 0.25) - 0.5) * 30.0);
    col += pal(uHue + 0.25) * pulse * 0.5 * uLoud;
    if (uMode < 0.5) {
        float side = mod(floor(uBeatN), 2.0) * 2.0 - 1.0;
        float beam = pow(max(cos(a - uBeatN * PI * 0.5), 0.0), 8.0);
        vec3 siren = mix(vec3(1.0, 0.06, 0.12), vec3(0.12, 0.25, 1.0), step(0.0, p.x * side));
        col += siren * (0.08 + 0.7 * beam) * (0.3 + uLoud) * smoothstep(0.15, 1.2, r);
    }
    col *= smoothstep(0.0, 0.35, r);
    col += pal(uHue + 0.3) * 0.6 * exp(-r * 6.0) * (0.4 + uBass);
    return col;
}
