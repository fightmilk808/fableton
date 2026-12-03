// Topographic bands over warped terrain; the bass lifts a hill in the middle, the snare lights the contour lines.
// mode 0: fine bands; mode 1: wide bands, filled.
vec3 scene(vec2 uv, vec2 p) {
    vec2 q = p * 1.1 * rot(uFlow * 0.02);
    float h = fbm(q * 1.3 + vec2(fbm(q * 1.7 + uFlow * 0.05), fbm(q * 1.7 - uFlow * 0.04 + 3.1)) * 1.8);
    h += 0.18 * uBass * exp(-length(p) * 1.5);
    float bands = uMode < 0.5 ? 22.0 : 11.0;
    float x = h * bands - uFlow * 0.6;
    float l = abs(fract(x) - 0.5);
    float line = exp(-l * (uMode < 0.5 ? 20.0 : 12.0) * (1.0 - 0.4 * uKick));
    vec3 col = pal(floor(x) * 0.07 + uHue) * (uMode < 0.5 ? 0.12 + 0.3 * h : 0.35 + 0.4 * h);
    col += pal(floor(x) * 0.07 + 0.5) * line * (0.5 + 1.5 * uSnare + 0.5 * uHat);
    return col;
}
