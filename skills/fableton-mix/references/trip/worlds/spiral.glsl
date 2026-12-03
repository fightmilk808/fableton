// Feedback: last frame turned and pushed outward, new ink on top (a ring of the spectrum and orbiting sparks),
// so every sound leaves a spiralling trail. Give it feedback 0 in the show; it makes its own.
// mode 0: ink grows outward; mode 1: it falls inward.
vec3 scene(vec2 uv, vec2 p) {
    float r = length(p), a = atan(p.y, p.x);
    float zoom = uMode < 0.5 ? 0.965 - 0.015 * uKick : 1.03 + 0.015 * uKick;
    vec3 prev = texture(uPrev, uvOf(p * rot(0.025 + 0.035 * uBass) * zoom)).rgb;
    prev = max(hueShift(prev, 0.012) * (0.86 - 0.05 * (1.0 - uLoud)) - 0.015, 0.0);
    float ang01 = fract(a / TAU + 0.5);
    float sp = spec(abs(ang01 * 2.0 - 1.0));
    float rad = uMode < 0.5 ? 0.12 + 0.25 * sp : 0.75 + 0.3 * sp;
    vec3 ink = pal(ang01 + uHue + uT * 0.05) * exp(-abs(r - rad) * 80.0) * (0.7 + uKick);
    for (int k = 0; k < 5; k++) {
        float ak = float(k) * TAU / 5.0 + uFlow * 0.3;
        vec2 d = (0.3 + 0.12 * uBass) * vec2(cos(ak), sin(ak));
        ink += pal(float(k) * 0.2 + uHue) * exp(-length(p - d) * 55.0) * (0.4 + 1.5 * uHat + uVoxHit);
    }
    return prev + ink;
}
