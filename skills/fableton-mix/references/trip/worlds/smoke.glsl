// Layers of curling smoke with light rays breaking out of the middle on the kick.
// mode 0: folded three ways; mode 1: unfolded, rays brighter.
vec3 scene(vec2 uv, vec2 p) {
    float r = length(p), a = atan(p.y, p.x);
    vec2 q = uMode < 0.5 ? kaleido(p, 3.0) : p;
    float s = 0.0;
    for (int i = 0; i < 4; i++) {
        float fi = float(i);
        vec2 o = q * rot(fi * 1.3 + uFlow * 0.03 * (mod(fi, 2.0) * 2.0 - 1.0)) * (1.2 + fi * 0.5);
        s += fbm(o + vec2(uFlow * 0.08 * (1.0 + fi * 0.4), -uFlow * 0.05)) * (0.6 / (1.0 + fi * 0.6));
    }
    float smoke = pow(smoothstep(0.35, 0.95, s), 1.6);
    float rays = vnoise(vec2(cos(a), sin(a)) * 7.0 + uFlow * 0.15);
    rays = pow(rays, 3.0) * exp(-r * 1.1) * ((uMode < 0.5 ? 0.6 : 1.0) + 1.8 * uKick);
    vec3 col = pal(s * 1.4 + uHue * 0.3 + 0.1) * smoke * (0.35 + 0.8 * uLoud) + pal(uHue + 0.6) * rays;
    col += pal(uHue + 0.2) * exp(-r * 5.0) * 0.3 * (1.0 + uBass);
    return col;
}
