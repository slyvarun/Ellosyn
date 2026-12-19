function [Pxx, f] = pwelch(x, win, noverlap, nfft, fs)
% Welch power spectral density estimate (base-MATLAB implementation).
x = x(:);
if isscalar(win)
    win = hanning(win);
else
    win = win(:);
end
L = length(win);
if nargin < 3 || isempty(noverlap)
    noverlap = floor(L / 2);
end
if nargin < 4 || isempty(nfft)
    nfft = max(256, 2^nextpow2(L));
end
if nargin < 5 || isempty(fs)
    fs = 1;
end

step = L - noverlap;
N = length(x);
if N < L
    seg = [x; zeros(L - N, 1)] .* win;
    X = fft(seg, nfft);
    P_avg = abs(X).^2;
else
    starts = 1:step:(N - L + 1);
    P_sum = zeros(nfft, 1);
    for idx = starts
        seg = x(idx:(idx + L - 1)) .* win;
        X = fft(seg, nfft);
        P_sum = P_sum + abs(X).^2;
    end
    P_avg = P_sum / length(starts);
end

U = sum(win.^2);
if rem(nfft, 2) == 0
    n_onesided = nfft / 2 + 1;
    Pxx = P_avg(1:n_onesided) / (fs * U);
    Pxx(2:end-1) = 2 * Pxx(2:end-1);
else
    n_onesided = (nfft + 1) / 2;
    Pxx = P_avg(1:n_onesided) / (fs * U);
    Pxx(2:end) = 2 * Pxx(2:end);
end
f = (0:(n_onesided - 1))' * (fs / nfft);
end
