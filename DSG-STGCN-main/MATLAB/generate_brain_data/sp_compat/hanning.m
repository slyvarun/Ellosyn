function w = hanning(N)
% Symmetric Hann window matching MATLAB Signal Processing Toolbox hanning(N).
if N == 1
    w = 1;
else
    k = (1:N)';
    w = 0.5 * (1 - cos(2 * pi * k / (N + 1)));
end
end
