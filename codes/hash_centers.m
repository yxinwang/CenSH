function [HCenter, info] = hash_centers(nbits, k)
% Learn a constant-weight bank and order its rows for class allocation.
    validateattributes(nbits, {'numeric'}, {'scalar','integer','finite','>=',16});
    validateattributes(k, {'numeric'}, {'scalar','integer','finite','>=',2});
    assert(mod(nbits,4)==0,'CenSH:InvalidBits', ...
        'The code length must be a multiple of four and at least 16.');
    previous_rng = rng;
    restore_rng = onCleanup(@() rng(previous_rng));
    pars.seed = 40; rng('default'); rng(pars.seed);
    pars.rho = 1e-5;
    pars.gamma = 1; % Eq. (9): no golden-ratio over-relaxation.
    pars.error_tol = 1e-6;

    pars.nbits = nbits;
    pars.d = pars.nbits/4;
    pars.weight = pars.nbits/2;
    pars.c_max = k; % Requested center-bank capacity.
    pars.c_new = pars.c_max;
    pars.total_rounds = 1; % The bank is constructed once before allocation.

    HCenter = [];
    for t = 1:pars.total_rounds
        [HCenter, mean_history] = generate_hash_centers(HCenter, pars);
        [~, ~, pars.now_min, ~, ~] = cal_hamm(HCenter);
        assert(all(HCenter(:)==-1 | HCenter(:)==1) ...
            && all(sum(HCenter==1,2)==pars.weight) ...
            && pars.now_min>=pars.d,'CenSH:InvalidCenters', ...
            'The learned bank violates binary, constant-weight or distance constraints.');
    end
    % Eqs. (10)-(11): order once; callers should not shuffle the rows again.
    [HCenter, order] = max_min_allocation(HCenter);
    info.pars = pars;
    info.order = order;
    info.mean_distance_history = mean_history;
    numCenters = size(HCenter,1);
    info.objective_history = numCenters*(numCenters-1) ...
        *(nbits-2*mean_history); % Eq. (2).
    info.final_objective = sum(sum(HCenter,1).^2)-numel(HCenter);

end

function [best_B, mean_history] = generate_hash_centers(best_B, pars)
    bit = pars.nbits;
    rho = pars.rho;
    gamma = pars.gamma;
    error_tol = pars.error_tol;
    mean_history = [];

    if isempty(best_B) % Original batch-initialization branch.
        c_now = pars.c_new;
        d_max_now = pars.d; % Eq. (3): fixed r/4.
        best_B = init_hash(c_now, bit);
        [best_st,~,~,~,~] = cal_hamm(best_B);
        [best_B,mean_history] = Lp_box(best_B,best_B,c_now,d_max_now, ...
            bit,rho,gamma,error_tol,best_st);
    else % Preserve the original optional one-at-a-time extension branch.
        for add_idx = 1:pars.c_new
            c_now = size(best_B,1)+1;
            d_max_now = pars.d;
            new_center = init_hash(1,bit,best_B);
            [new_center,~] = Lp_box_one(new_center,best_B,d_max_now, ...
                c_now,bit,rho,gamma,error_tol);
            best_B = [best_B;new_center];
        end
        [mean_history,~,~,~,~] = cal_hamm(best_B);
    end
end

function hash_centers = init_hash(n_class, bit, existing)
% Eq. (1): random balanced initialization with a feasible distance margin.
% Optional existing rows support the original incremental helper branch.
    if nargin<3, existing = zeros(0,bit); end
    hash_centers = zeros(n_class,bit);
    for i = 1:n_class
        H = [existing;hash_centers(1:i-1,:)];
        accepted = false;
        for trial = 1:100000
            candidate = -ones(1,bit);
            candidate(randperm(bit,bit/2)) = 1;
            if get_min(candidate,H)>=bit/4
                hash_centers(i,:) = candidate;
                accepted = true;
                break;
            end
        end
        assert(accepted,'CenSH:InitializationFailed', ...
            'Could not construct a feasible constant-weight bank at %d bits.',bit);
    end
end

function [st, mean_val, min_val, var_val, max_val] = cal_hamm(H)
    dist = [];
    n = size(H, 1);
    for i = 1:n
        for j = (i+1):n
            TF = sum(H(i, :) ~= H(j, :));
            dist = [dist, TF];
        end
    end

    if isempty(dist)
        st = 0; mean_val = 0; min_val = inf; var_val = 0; max_val = 0;
        return;
    end

    mean_val = mean(dist);
    min_val = min(dist);
    var_val = var(dist);
    max_val = max(dist);
    st = mean_val; % Eq. (1): no minimum-distance/variance heuristic in the objective.
end

% Minimum distance to the existing centers.
function min_val = get_min(b, H)
    if isempty(H)
        min_val = inf;
        return;
    end
    temp = zeros(1, size(H, 1));
    for i = 1:size(H, 1)
        temp(i) = sum(b ~= H(i, :));
    end
    min_val = min(temp);
end

% Mean and minimum distance for one center.
function [st, min_val] = cal_one_hamm(b, H)
    temp = 0.5 * (length(b) - H * b');
    min_val = min(temp);
    st = mean(temp); % Eq. (1): maximize mean distance, subject to min distance.
end

function flag = in_range(z1, z2, z3, z4, bit)
% Eq. (4): box, sphere, zero-sum hyperplane, nonnegative distance slack.
    flag = true;
    if any(z1 < -1) || any(z1 > 1)
        flag = false; return;
    end
    if any(z4 < 0)
        flag = false; return;
    end
    if abs(sum(z2.^2)-bit)>1e-6 || abs(sum(z3))>1e-6
        flag = false; return;
    end
end

function result = cal_Cx(x, H)
    result = (H * x')';
end

function M = cal_M(H)
    M = H' * H; % Eq. (6): no division by the number of other centers.
end

function b_vec = cal_b(H)
    b_vec = ones(1,size(H,1)) * H; % Eqs. (3),(6): sum_j p_j, not mean_j p_j.
end

function [best_B, H_out] = Lp_box_one(b,H,d_max_now,n_class,bit,rho,gamma,error_tol)
% Original solver interface retained; n_class is not needed in Eq. (6).
    b = double(b);
    H = double(H);
    d = bit-2*d_max_now; % With d_max_now=r/4, the inner-product bound is r/2.
    M = cal_M(H);
    C = cal_b(H);
    out_iter = 300;
    in_iter = 1; % One Eqs. (6),(8),(9) cycle per penalty update.
    upper_rho = 1e7;
    learning_fact = 1.09;

    best_B = balanced_sign(b);
    [best_eval,best_min] = cal_one_hamm(best_B,H);
    assert(best_min>=d_max_now,'CenSH:InfeasibleStart', ...
        'The initial center must satisfy the distance constraint.');
    z1 = b;
    z2 = b;
    z3 = b; % Zero-sum auxiliary variable.
    z4 = d-cal_Cx(b,H); % Distance slack.
    y1 = zeros(1,bit);
    y2 = zeros(1,bit);
    y3 = zeros(1,bit); % Zero-sum multiplier.
    y4 = zeros(1,size(H,1));

    % Eq. (6): left = 3*rho*I + rho*H'*H. Factor left/rho once,
    % which is algebraically identical and avoids repeated factorizations.
    left = decomposition(3*eye(bit)+M,'chol');
    for e = 1:out_iter
        for ei = 1:in_iter
            right = rho*z1' + rho*z2' + rho*z3' + rho*H'*(d-z4)' ...
                - y1' - y2' - y3' - H'*y4' - C';
            b = (left \ (right/rho))';
            old_z1 = z1; old_z2 = z2; old_z3 = z3; old_z4 = z4;

            % Eq. (8): all four projections, including constant weight.
            z1 = b+y1/rho;
            z1(z1>1) = 1; z1(z1<-1) = -1;
            z2 = b+y2/rho;
            if norm(z2)==0
                z2 = best_B; % A valid projection of zero onto the sphere.
            else
                z2 = sqrt(bit)*z2/norm(z2);
            end
            z3 = b+y3/rho;
            z3 = z3-mean(z3);
            z4 = d-cal_Cx(b,H)-y4/rho;
            z4(z4<0) = 0;

            % Eq. (9); gamma is set to 1 by hash_centers.
            y1 = y1+gamma*rho*(b-z1);
            y2 = y2+gamma*rho*(b-z2);
            y3 = y3+gamma*rho*(b-z3);
            y4 = y4+gamma*rho*(cal_Cx(b,H)+z4-d);
        end

        % Finite-iteration rounding is a numerical safeguard, not an extra
        % paper objective: keep a feasible incumbent that improves Eq. (1).
        candidate = balanced_sign(b);
        [eval_val,mini] = cal_one_hamm(candidate,H);
        if mini>=d_max_now && eval_val>best_eval
            best_eval = eval_val;
            best_B = candidate;
        end
        primal = max([norm(b-z1,inf),norm(b-z2,inf),norm(b-z3,inf), ...
            norm(cal_Cx(b,H)+z4-d,inf)]);
        dual = rho*norm((z1-old_z1)+(z2-old_z2)+(z3-old_z3) ...
            -(z4-old_z4)*H,inf);
        if in_range(z1,z2,z3,z4,bit) && primal<error_tol && dual<error_tol
            break;
        end
        rho = min(learning_fact*rho,upper_rho);
    end
    H_out = H;
end

function [best_B,mean_history] = Lp_box(B,best_B,n_class,d_max_now,bit,rho,gamma,error_tol,best_st)
    count = 0;
    mean_history = best_st;
    for oo = 1:50 % Retain the original outer bank-sweep limit.
        for i = 1:n_class
            H = [B(1:i-1,:);B(i+1:end,:)];
            [B(i,:),~] = Lp_box_one(B(i,:),H,d_max_now,n_class,bit,rho,gamma,error_tol);
        end
        [eval_st,~,eval_min,~,~] = cal_hamm(B);
        if eval_min>=d_max_now && all(sum(B,2)==0) && eval_st>best_st
            best_st = eval_st;
            best_B = B;
            count = 0;
        else
            count = count+1;
        end
        mean_history(end+1) = best_st;
        % Do not stop just because the distance is feasible: Eq. (1) still
        % optimizes the average. Stop on no improvement or its global bound.
        if count>=1 || all(sum(best_B,1)==0)
            break;
        end
    end
end

function b = balanced_sign(x)
% Nearest binary row with exactly r/2 positive bits; sign(x) alone can
% violate the constant-weight constraint after numerical optimization.
    [~,idx] = sort(x,'descend');
    b = -ones(size(x));
    b(idx(1:numel(x)/2)) = 1;
end

function [HCenter,order] = max_min_allocation(HCenter)
% Eqs. (10)-(11): start with a farthest pair, then maximize distance to prefix.
    n = size(HCenter,1);
    distances = (size(HCenter,2)-HCenter*HCenter')/2;
    pairs = distances;
    pairs(tril(true(n))) = -Inf;
    [~,idx] = max(pairs(:));
    [first,second] = ind2sub([n,n],idx);
    order = zeros(1,n);
    order(1:2) = [first,second];
    selected = false(n,1);
    selected(order(1:2)) = true;
    minimum = min(distances(:,order(1:2)),[],2);
    for i = 3:n
        minimum(selected) = -Inf;
        [~,next] = max(minimum);
        order(i) = next;
        selected(next) = true;
        minimum = min(minimum,distances(:,next));
    end
    HCenter = HCenter(order,:);
end
