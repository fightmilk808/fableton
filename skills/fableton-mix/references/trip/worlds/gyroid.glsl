// Swimming through a lattice surface: walls thicken on the kick, rings sweep down it on every beat, a finer lattice
// glows inside the walls and sparkles on the hats. mode 0: a gyroid; mode 1: a Schwarz P surface, wider and slower.
float field(vec3 q) { return uMode < 0.5 ? dot(sin(q), cos(q.yzx)) : (cos(q.x) + cos(q.y) + cos(q.z)); }
float map(vec3 p) {
    float sc = uMode < 0.5 ? 3.2 : 2.4;
    return (abs(field(p * sc)) / sc - (0.07 + 0.06 * uKick)) * 0.7;
}
vec3 scene(vec2 uv, vec2 p) {
    float sc = uMode < 0.5 ? 3.2 : 2.4;
    vec3 ro = vec3(uMode < 0.5 ? vec2(PI * 0.5, 0.0) / sc : vec2(PI) / sc, uFlow * (uMode < 0.5 ? 0.35 : 0.25));
    vec3 rd = normalize(vec3(p, 1.8));
    rd.xy *= rot(uFlow * 0.03);
    rd.yz *= rot(0.45 + 0.2 * sin(uFlow * 0.05));
    rd.xz *= rot(0.4 * sin(uFlow * 0.023));
    float t = 0.0, glow = 0.0;
    bool hit = false;
    for (int i = 0; i < 120; i++) {
        float d = map(ro + rd * t);
        glow += exp(-max(d, 0.0) * 30.0) * 0.006;
        if (d < 0.001) { hit = true; break; }
        if (t > 12.0) break;
        t += d;
    }
    vec3 col = vec3(0.0);
    if (hit) {
        vec3 pos = ro + rd * t;
        vec2 e = vec2(0.002, 0.0);
        vec3 nrm = normalize(vec3(map(pos + e.xyy) - map(pos - e.xyy), map(pos + e.yxy) - map(pos - e.yxy),
                                  map(pos + e.yyx) - map(pos - e.yyx)));
        float dif = 0.5 + 0.5 * dot(nrm, normalize(vec3(-0.4, 0.7, -0.6)));
        float rim = pow(1.0 - abs(dot(nrm, rd)), 3.0);
        vec3 q = pos * sc;
        float vein = exp(-abs(field(q * 3.1)) * 7.0);
        float ring = exp(-abs(fract(pos.z * 1.2 - uBeatN * 0.5) - 0.5) * 22.0);
        col = pal(pos.z * 0.08 + uHue + 0.15 * nrm.x) * (0.12 + 0.75 * dif);
        col += pal(pos.z * 0.08 + uHue + 0.5) * vein * (0.35 + 0.9 * uBass);
        col += pal(uHue + 0.25) * ring * (0.25 + 1.6 * uKick);
        col += pal(uHue + 0.7) * rim * (0.3 + 1.2 * uSnare);
        col += vec3(1.0) * step(0.985, hash12(floor(q.xy * 12.0) + floor(q.z * 12.0))) * uHat * 2.0;
        col *= exp(-t * 0.3);
    }
    col += pal(uHue + 0.3) * glow * (0.4 + 0.8 * uBass);
    return col;
}
