function [plan, cost, exitflag] = schedule_milp(power, rate, maxH, price, target, cap, avail)
%SCHEDULE_MILP  Energy-cost-optimal production schedule. Called by ProcessIQ from Python.
%   Same model as energy_scheduler.m, but as a FUNCTION so Python can pass data in
%   and get the answer back (through the MATLAB Engine API for Python).
%
%   Inputs
%     power  - kW per machine            (nM values)
%     rate   - units/hour per machine    (nM values)
%     maxH   - max running hours/machine (nM values)
%     price  - $/kWh for hours 0..23     (24 values)
%     target - units needed per day
%     cap    - plant power cap (kW)
%     avail  - nM x 24 matrix, 1 = machine available that hour, 0 = down
%   Outputs
%     plan     - nM x 24 matrix of 0/1 (1 = machine runs that hour)
%     cost     - electricity cost of the plan ($)
%     exitflag - intlinprog exit flag (> 0 means a solution was found)

power = power(:); rate = rate(:); maxH = maxH(:); price = price(:);   % force column vectors
nM = numel(power); T = 24; nV = nM*T;

% Variable order: machine i, hour t (1-based) -> index (i-1)*T + t
f = reshape((power * price')', [], 1);           % cost of running each (machine, hour)

A = zeros(1 + T + nM, nV); b = zeros(1 + T + nM, 1);
A(1, :) = -repelem(rate', T);  b(1) = -target;   % production >= target
for t = 1:T                                      % power cap every hour
    A(1 + t, t:T:nV) = power';  b(1 + t) = cap;
end
for i = 1:nM                                     % max hours per machine
    A(1 + T + i, (i-1)*T + (1:T)) = 1;  b(1 + T + i) = maxH(i);
end

lb = zeros(nV, 1);
ub = reshape(avail', [], 1);                     % downtime: upper bound 0

opts = optimoptions('intlinprog', 'Display', 'off');
[x, cost, exitflag] = intlinprog(f, 1:nV, A, b, [], [], lb, ub, opts);

if exitflag > 0
    plan = reshape(round(x), T, nM)';
else
    plan = zeros(nM, T); cost = NaN;
end
end
