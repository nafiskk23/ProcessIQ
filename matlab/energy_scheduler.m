%% energy_scheduler.m — Energy-cost-optimal production schedule (MILP)
% Same model as processiq/scheduler.py, written in MATLAB with intlinprog.
% Run from the ProcessIQ/matlab folder:  >> energy_scheduler
% Requires: Optimization Toolbox (intlinprog).
%
% Decision variable x(i,t) = 1 if machine i runs during hour t, else 0.
% Minimize   sum_i sum_t  power(i) * price(t) * x(i,t)
% Subject to sum_i sum_t  rate(i) * x(i,t)  >= target       (production)
%            sum_i        power(i) * x(i,t) <= cap   for all t (power cap)
%            sum_t        x(i,t)            <= maxH(i) for all i
%            x(i,t) = 0 during downtime

clear; clc;

%% 1) Setup: machines, prices, plant limits
M      = readtable('../data/machines.csv');
P      = readtable('../data/prices.csv');
power  = M.power_kw;            % kW per machine        (nM x 1)
rate   = M.units_per_hour;      % units/hour            (nM x 1)
maxH   = M.max_hours;           % max running hours     (nM x 1)
price  = P.price_per_kwh;       % $/kWh for hours 0..23 (24 x 1)
target = 900;                   % units per day
cap    = 120;                   % kW plant demand limit
nM = height(M); T = 24; nV = nM*T;

% Downtime: machine index, first hour, last hour + 1 (hours are 0-based like the CSV)
downtime = [3, 2, 6];           % Press 3 down from 02:00 to 06:00. Use [] for none.

% Variable ordering: x is a vector; machine i, hour t (0-based) -> index (i-1)*T + t + 1
idx = @(i,t) (i-1)*T + t + 1;

%% 2) Build the MILP
f = reshape((power * price')', [], 1);      % cost of each (machine, hour)

A = []; b = [];
% Production (>= becomes <= by multiplying by -1)
A = [A; -repelem(rate', T)];   b = [b; -target];
% Power cap per hour
for t = 0:T-1
    row = zeros(1, nV);
    for i = 1:nM, row(idx(i,t)) = power(i); end
    A = [A; row]; b = [b; cap];
end
% Max hours per machine
for i = 1:nM
    row = zeros(1, nV); row(idx(i,0):idx(i,T-1)) = 1;
    A = [A; row]; b = [b; maxH(i)];
end

lb = zeros(nV,1); ub = ones(nV,1);
for k = 1:size(downtime,1)
    i = downtime(k,1);
    for t = downtime(k,2):downtime(k,3)-1, ub(idx(i,t)) = 0; end
end

%% 3) Solve
opts = optimoptions('intlinprog','Display','off');
[x, cost, flag] = intlinprog(f, 1:nV, A, b, [], [], lb, ub, opts);
if flag <= 0, error('No feasible schedule: check target, cap and downtime.'); end
plan = reshape(round(x), T, nM)';           % nM x 24 matrix of 0/1
fprintf('Optimized cost: $%.2f   Units: %d\n', cost, rate' * sum(plan,2));

%% 4) Visualize: Gantt chart with price-tier shading
figure('Name','Optimized schedule');
hold on;
tierColor = containers.Map({'off-peak','mid-peak','peak'}, ...
                           {[.91 .96 .91],[1 .97 .88],[1 .92 .93]});
for t = 0:T-1
    fill([t t+1 t+1 t], [0.4 0.4 nM+0.6 nM+0.6], tierColor(P.tier{t+1}), 'EdgeColor','none');
end
for i = 1:nM
    for t = find(plan(i,:)) - 1
        rectangle('Position',[t, i-0.3, 1, 0.6], 'FaceColor',[.08 .4 .75], 'EdgeColor','none');
    end
end
for k = 1:size(downtime,1)
    rectangle('Position',[downtime(k,2), downtime(k,1)-0.3, downtime(k,3)-downtime(k,2), 0.6], ...
              'EdgeColor',[.78 .16 .16], 'LineWidth',2, 'LineStyle','--');
end
set(gca,'YTick',1:nM,'YTickLabel',M.name,'YDir','reverse','XTick',0:2:24);
xlim([0 24]); xlabel('Hour of day'); title('Optimized production schedule');
hold off;
