function [w_opt, loss_history, auc_history, test_error_history] = ASCG(X, y, X_test, y_test, w0, lambda, mini_batch, num_of_epoch, max_iter)
% ASCG - Accelerated Stochastic Conjugate Gradient Algorithm
% Based on the paper: "Accelerated Stochastic Conjugate Gradient for a Class of Convex Optimization"
% X: N x d training data
% y: N x 1 labels in {-1, +1}
% X_test: test data
% y_test: test labels
% w0: initial weight vector
% lambda: regularization parameter
% mini_batch: mini-batch size
% max_epoch: maximum number of epochs
% max_iter: maximum number of iterations per epoch

    num_train = size(X,1);
    w = w0;
    loss_history = zeros(max_iter, 1);
    auc_history = zeros(max_iter, 1);
    test_error_history = zeros(max_iter, 1); % 测试误差率历史
    
    % Store convergence history
    loss_history(1) = compute_loss(X, y, w0, lambda);
        
    % 记录测试 AUC
    auc_history(1) = compute_auc(X_test, y_test, w0);
    
    test_error_history(1) = compute_test_error(X_test, y_test, w0); 
    
    % Wolfe line search parameters
    rho = 0.0001;
    sigma = 0.1;
    
    for k = 2:max_iter
        % Store reference point for variance reduction
        w_ref = w;
        grad_full_ref = full_gradient(X, y, w_ref, lambda);
        
        % Initialize for current epoch
        v_prev = grad_full_ref;
        d_prev = -v_prev;
        
        for t = 1:num_of_epoch
            % Randomly sample mini-batch
            idx = randperm(num_train, mini_batch);
            X_batch = X(idx, :);
            y_batch = y(idx);
            
            % Wolfe line search
            alpha = wolfe_line_search_ascg(X_batch, y_batch, w, d_prev, lambda, rho, sigma);
            
            % Compute intermediate point z = w + alpha * d_prev
            z = w + alpha .* d_prev;
            
            % Compute gradient at z for acceleration
            grad_z_batch = full_gradient(X_batch, y_batch, z, lambda);
            
            % Compute acceleration parameters
            a_k = alpha * (v_prev' * d_prev);
            y_k = v_prev - grad_z_batch;
            b_k = -alpha * (y_k' * d_prev);
      
            % calculation of the next point x
            if b_k ~= 0
                eta_k = -a_k / b_k;
                w =  w + eta_k * alpha .* d_prev;
            else
                w =  w + alpha .* d_prev;
            end
            
            % Compute variance reduced gradient for next iteration
            idx_next = randperm(num_train, mini_batch);
            X_next = X(idx_next, :);
            y_next = y(idx_next);
            
            v_new = full_gradient(X_next, y_next, w, lambda) - full_gradient(X_next, y_next, w_ref, lambda) + grad_full_ref;
            
            % Fletcher-Reeves beta
            % beta = (v_new' * v_new) / (v_prev' * v_prev);
            beta = max(0, v_new' * (v_new - v_prev) / (v_prev' * v_prev));
            
            % Update search direction
            d_new = -v_new + beta .* d_prev;
            
            % Restart criterion
            if abs(v_new' * v_prev) > 0.2 * norm(v_new)^2
                d_new = -v_new;
            end  
            
            v_prev = v_new;
            d_prev = d_new;    
            
        end
        
        % 记录目标函数值
        loss_history(k) = compute_loss(X, y, w, lambda);

        % 记录测试 AUC
        auc_history(k) = compute_auc(X_test, y_test, w); 
        
        test_error_history(k) = compute_test_error(X_test, y_test, w); 
        
    end
    w_opt = w;
end



%% Wolfe line search for ASCG
function alpha = wolfe_line_search_ascg(X, y, w, d, lambda, rho, sigma)
    alpha = 1.0;
    alpha_min = 1e-10;
    alpha_max = 1e10;
    max_ls = 20;
    
    f_current = compute_loss(X, y, w, lambda);
    g_current = full_gradient(X, y, w, lambda);
    initial_slope = g_current' * d;
    
    if initial_slope >= 0
        alpha = 0;
        return;
    end
    
    for i = 1:max_ls
        w_trial = w + alpha * d;
        f_trial = compute_loss(X, y, w_trial, lambda);
        g_trial = full_gradient(X, y, w_trial, lambda);
        
        % Check first Wolfe condition (sufficient decrease)
        if f_trial > f_current + rho * alpha * initial_slope
            % Reduce step size
            alpha_max = alpha;
            alpha = 0.5 * (alpha_min + alpha_max);
            continue;
        end
        
        % Check second Wolfe condition (curvature condition)
        current_slope = g_trial' * d;
        if current_slope < sigma * initial_slope
            % Increase step size
            alpha_min = alpha;
            if alpha_max < 1e9
                alpha = 0.5 * (alpha_min + alpha_max);
            else
                alpha = 2 * alpha;
            end
        else
            % Both conditions satisfied
            break;
        end
        
        % Ensure alpha stays within reasonable bounds
        alpha = max(alpha_min, min(alpha, alpha_max));
        
        if alpha_max - alpha_min < 1e-10
            break;
        end
    end
end


%% Full gradient calculation
function grad = full_gradient(X, y, w, lambda)
    N = size(X, 1);
    z = X * w;
    sig = 1 ./ (1 + exp(-y .* z));
    grad = (1/N) * (X' * ((sig - 1) .* y)) + lambda .* w;
end

%% Loss function calculation
function loss = compute_loss(X, y, w, lambda)
    N = size(X, 1);
    z = X * w;
    loss = (1/N) * sum(log(1 + exp(-y .* z))) + 0.5 * lambda * norm(w)^2;
end

%% 子函数：计算 AUC  
function auc = compute_auc(X, y, w)
    scores = X * w;
    [~, order] = sort(scores, 'descend');
    y_sorted = y(order);
    pos = sum(y == 1); neg = sum(y == 1);
    rank_pos = find(y_sorted == -1);
    auc = (sum(rank_pos) - pos*(pos+1)/2) / (pos * neg);
end

%% 计算测试误差率
function error_rate = compute_test_error(X, y, w)
    scores = X * w;
    pred = sign(scores);
    error_rate = mean(pred ~= y);
end