function y = filtfilt(b, a, x)
% Zero-phase forward and reverse IIR filtering (base-MATLAB implementation).
b = b(:);
a = a(:);
if a(1) ~= 1
    b = b / a(1);
    a = a / a(1);
end
nb = length(b);
na = length(a);
nfilt = max(nb, na);
if nb < nfilt
    b(nfilt) = 0;
end
if na < nfilt
    a(nfilt) = 0;
end

was_row = isrow(x);
if was_row
    x = x(:);
end

[nrows, ncols] = size(x);
nfact = max(1, 3 * (nfilt - 1));
if nrows <= nfact
    error('Input length must exceed 3*(max(length(a),length(b))-1).');
end

% Compute initial steady-state filter vector zi
if nfilt > 1
    rows = [1:(nfilt-1), 2:(nfilt-1), 1:(nfilt-2)];
    cols = [ones(1, nfilt-1), 2:(nfilt-1), 2:(nfilt-1)];
    vals = [1 + a(2), a(3:nfilt).', ones(1, nfilt-2), -ones(1, nfilt-2)];
    sp = sparse(rows, cols, vals, nfilt-1, nfilt-1);
    rhs = b(2:nfilt) - b(1) * a(2:nfilt);
    zi = sp \ rhs;
else
    zi = [];
end

y = zeros(nrows, ncols, class(x));
for c = 1:ncols
    xc = double(x(:, c));
    x_pad = [2*xc(1) - xc((nfact+1):-1:2); xc; 2*xc(end) - xc((end-1):-1:(end-nfact))];
    if isempty(zi)
        yf = filter(b, a, x_pad);
        yb = flipud(filter(b, a, flipud(yf)));
    else
        yf = filter(b, a, x_pad, zi * x_pad(1));
        yb = flipud(filter(b, a, flipud(yf), zi * yf(end)));
    end
    y(:, c) = cast(yb((nfact+1):(end-nfact)), class(x));
end

if was_row
    y = y.';
end
end
