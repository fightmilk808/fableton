// Flying through the caverns of an Apollonian fractal (sphere inversions in a repeating lattice, raymarched).
// The inversion strength swells with the bass, the camera lunges on the kick, edges glow on the hats.
// mode 0: inversion 1.15 and horizontal shelves; mode 1: inversion 1.35 and diagonal shelves.
vec4 g_orb;
float map(vec3 p) {
    float s = (uMode < 0.5 ? 1.15 : 1.35) + 0.12 * uBass;
    float scale = 1.0;
    g_orb = vec4(1000.0);
    for (int i = 0; i < 8; i++) {
        p = -1.0 + 2.0 * fract(0.5 * p + 0.5);
        float r2 = dot(p, p);
        g_orb = min(g_orb, vec4(abs(p), r2));
        float k = s / r2;
        p *= k;
        scale *= k;
    }
    return 0.25 * abs(uMode < 0.5 ? p.y : 0.7071 * (p.x + p.z)) / scale;
}
vec3 scene(vec2 uv, vec2 p) {
    float tm = uFlow * 0.16;
    vec3 ro = vec3(2.8 * cos(0.1 + 0.33 * tm), 0.4 + 0.3 * cos(0.37 * tm), 2.8 * cos(0.5 + 0.35 * tm));
    vec3 ta = vec3(1.9 * cos(1.2 + 0.41 * tm), 0.4 + 0.1 * cos(0.27 * tm), 1.9 * cos(2.0 + 0.38 * tm));
    float roll = 0.2 * cos(0.1 * tm);
    vec3 cw = normalize(ta - ro), cp = vec3(sin(roll), cos(roll), 0.0);
    vec3 cu = normalize(cross(cw, cp)), cv = normalize(cross(cu, cw));
    vec3 rd = normalize(p.x * cu + p.y * cv + (2.0 - 0.35 * uKick) * cw);
    float t = 0.01, glow = 0.0;
    bool hit = false;
    for (int i = 0; i < 140; i++) {
        float d = map(ro + rd * t);
        glow += exp(-d * 300.0) * 0.012;
        if (d < 0.0002 * t) { hit = true; break; }
        t += d;
        if (t > 16.0) break;
    }
    vec4 orb = g_orb;
    vec3 col = pal(uHue + 0.55) * 0.03;
    if (hit) {
        vec3 pos = ro + rd * t;
        vec2 e = vec2(max(0.0005 * t, 0.0001), 0.0);
        vec3 nrm = normalize(vec3(map(pos + e.xyy) - map(pos - e.xyy), map(pos + e.yxy) - map(pos - e.yxy),
                                  map(pos + e.yyx) - map(pos - e.yyx)));
        float ao = clamp(orb.w * 2.2, 0.0, 1.0);
        float dif = clamp(dot(nrm, normalize(vec3(0.6, 0.7, -0.5))), 0.0, 1.0);
        float back = clamp(0.5 - 0.5 * nrm.y, 0.0, 1.0);
        vec3 base = mix(pal(orb.w * 3.0 + uHue), pal(orb.x * 1.5 + 0.5 + uHue), clamp(orb.y * 3.0, 0.0, 1.0));
        col = base * (0.2 * back + 1.1 * dif + 0.25) * ao;
        col += pal(uHue + 0.3) * pow(1.0 - abs(dot(nrm, rd)), 4.0) * (0.3 + 1.4 * uHat + uSnare) * ao;
        col *= exp(-t * 0.22);
    }
    col += pal(uHue + 0.7) * glow * 0.12 * (0.5 + 1.5 * uKick);
    return col;
}
