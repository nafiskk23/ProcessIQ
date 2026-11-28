%% spc_check.m — X-bar control chart on sensor data
% Same method as processiq/spc.py. Run from ProcessIQ/matlab:  >> spc_check
%   1. Baseline = first 120 one-minute readings (healthy machine)
%   2. sigma = mean(|moving range|) / 1.128
%   3. 15-minute averages, limits = center +/- 3*sigma/sqrt(15)
%   4. Signal = 2 averages in a row outside the limits (same side)

clear; clc;
D = readtable('../data/sensor_data.csv');
machine = 'M3';  sensor = 'temperature_c';
baselineN = 120; n = 15; confirm = 2;

S = D(strcmp(D.machine_id, machine), :);
x = S.(sensor);  t = S.timestamp;

% Baseline statistics
base   = x(1:baselineN);
center = mean(base);
sigma  = mean(abs(diff(base))) / 1.128;
UCL = center + 3*sigma/sqrt(n);
LCL = center - 3*sigma/sqrt(n);

% 15-minute subgroup averages
nG    = floor(numel(x)/n);
means = mean(reshape(x(1:nG*n), n, nG))';
tG    = t(1:n:nG*n);

% Scan subgroups after the baseline for a confirmed signal
firstG = baselineN/n + 1; streak = 0; side = 0; signal = NaN;
for g = firstG:nG
    s = (means(g) > UCL) - (means(g) < LCL);        % +1 above, -1 below, 0 inside
    if s ~= 0 && s == side, streak = streak + 1; elseif s ~= 0, streak = 1; else, streak = 0; end
    side = s;
    if streak >= confirm, signal = g - confirm + 1; break; end
end

if isnan(signal)
    fprintf('%s %s: in control\n', machine, sensor);
else
    fprintf('%s %s: OUT OF CONTROL starting %s\n', machine, sensor, string(tG(signal), 'HH:mm'));
end

% Chart
figure('Name','Control chart'); hold on;
plot(t, x, 'Color', [.75 .75 .75]);
plot(tG, means, 'o-', 'Color', [.08 .4 .75], 'MarkerSize', 3);
yline(center, 'g'); yline(UCL, 'r--'); yline(LCL, 'r--');
if ~isnan(signal), xline(tG(signal), 'r', 'Signal'); end
title(sprintf('%s - %s (X-bar, n = %d)', machine, sensor, n), 'Interpreter', 'none');
legend('1-min readings','15-min average','Center','UCL','LCL','Location','northwest');
hold off;
