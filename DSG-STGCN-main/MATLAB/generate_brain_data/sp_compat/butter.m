function [b, a] = butter(n, Wn)
% Digital Butterworth filter design (lowpass scalar Wn, or bandpass 2-element Wn).
if numel(Wn) == 1
    u = 2 * tan(pi * Wn / 2);
    k = 1:n;
    p_lp = exp(1j * pi * (2*k + n - 1) / (2*n)) * u;
    z_d = -ones(1, n);
    p_d = (1 + p_lp / 2) ./ (1 - p_lp / 2);
    b = real(poly(z_d));
    a = real(poly(p_d));
    b = b * (sum(a) / sum(b));
elseif numel(Wn) == 2
    w1 = Wn(1);
    w2 = Wn(2);
    u1 = 2 * tan(pi * w1 / 2);
    u2 = 2 * tan(pi * w2 / 2);
    Bw = u2 - u1;
    w0 = sqrt(u1 * u2);

    k = 1:n;
    p_lp = exp(1j * pi * (2*k + n - 1) / (2*n));
    % Transform each lowpass pole to 2 bandpass poles
    half_bw = 0.5 * Bw * p_lp;
    rad = sqrt(half_bw.^2 - w0^2);
    p_bp = [half_bw + rad, half_bw - rad];

    p_d = (1 + p_bp / 2) ./ (1 - p_bp / 2);
    z_d = [ones(1, n), -ones(1, n)];

    b = real(poly(z_d));
    a = real(poly(p_d));

    % Normalize gain to 1 at bandpass center frequency
    wc = 2 * atan(w0 / 2);
    ejw = exp(1j * wc);
    gain = abs(polyval(b, ejw) / polyval(a, ejw));
    b = b / gain;
else
    error('sp_compat:butter only supports 1- or 2-element Wn.');
end
end
