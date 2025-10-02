function [w_opt, loss_history, auc_history, test_error_history] = SCGA(X, y, X_test, y_test, w0, lambda, mini_batch, max_iter)
% SCGA - Stochastic Conjugate Gradient Algorithm with variance reduction
% Based on the paper: "A mini-batch stochastic conjugate gradient algorithm with variance reduction"
% X: N x d training data
% y: N x 1 labels in {-1, +1}
% X_test: test data
% y_test: test labels
% w0: initial weight vector
% lambda: regularization parameter
% mini_batch: mini-batch size
% max_iter: maximum number of iterations

    [num_train, dim] = size(X);
    w = w0;
    loss_history = zeros(max_iter, 1);
    auc_history = zeros(max_iter, 1);
    test_error_history = zeros(max_iter, 1); % ≤‚ ‘ŒÛ≤Ó¬ ¿˙ ∑
    
    % Store convergence history
    loss_history(1) = compute_loss(X, y, w0, lambda);
        
    % º«¬º≤‚ ‘ AUC
    auc_history(1) = compute_auc(X_test, y_test, w0);
    
    test_error_history(1) = compute_test_error(X_test, y_test, w0); 
    
   
    
    % Initialize stored gradients (Algorithm 1, lines 1-6)
    stored_grads = zeros(dim, num_train); % Store gradients for each sample
    for i = 1:num_train
        stored_grads(:, i) = full_gradient_single(X(i,:), y(i), w, lambda);
    end
    mu_prev = mean(stored_grads, 2); % Full gradient average
   
    % Initial direction (Algorithm 1, lines 7-8)
    g_prev = mu_prev;
    p_prev = -g_prev;
    
    % Line search parameters
    c1 = 1e-4;
    c2 = 0.1;
    
    for k = 2:max_iter
        % Line search (Algorithm 1, line 12)
        alpha = line_search_scga(X, y, w, p_prev, lambda, mini_batch, c1, c2);
        
        % Update iterate (Algorithm 1, line 13)
        w = w + alpha * p_prev;
        
        % Randomly sample mini-batch (Algorithm 1, line 14)
        idx = randperm(num_train, mini_batch);
        X_batch = X(idx, :);
        y_batch = y(idx);
        
        % Compute current gradients for mini-batch (Algorithm 1, line 15)
        grad_Sk = full_gradient(X_batch, y_batch, w, lambda);
        
        % Compute ¶Ã_Sk (average of stored gradients for mini-batch) (Algorithm 1, line 16)
        mu_Sk = mean(stored_grads(:, idx), 2);
        
        % Compute stochastic gradient g_k (Algorithm 1, line 17)
        g_k = grad_Sk - mu_Sk + mu_prev;
        
        % Compute beta_k FR  (Algorithm 1, lines 19, Option I)
        beta_k = norm(g_k)^2 / norm(g_prev)^2;
        
        % Update search direction (Algorithm 1, line 20)
        p_k = -g_k + beta_k .* p_prev;
        
        % Update stored gradients (Algorithm 1, line 21)
        for j = 1:mini_batch
            sample_idx = idx(j);
            stored_grads(:, sample_idx) = full_gradient(X_batch(j,:), y_batch(j), w, lambda);
        end
        
        % Update full gradient average (Algorithm 1, line 22)
        mu_prev = mean(stored_grads, 2);
        
        % Store convergence history
        loss_history(k) = compute_loss(X, y, w, lambda);
        
        % º«¬º≤‚ ‘ AUC
        auc_history(k) = compute_auc(X_test, y_test, w);
        
        test_error_history(k) = compute_test_error(X_test, y_test, w); 
        
        % Update for next iteration
        g_prev = g_k;
        p_prev = p_k;
    
    end
    
    w_opt = w;
end

%% Line search for SCGA (stochastic Wolfe conditions)
function alpha = line_search_scga(X, y, w, p, lambda, batch_size, c1, c2)
    alpha = 1;
    max_ls = 20;
    
    % Sample a mini-batch for line search
    idx = randperm(size(X,1), batch_size);
    X_batch = X(idx, :);
    y_batch = y(idx);
    
    f_old = compute_loss(X_batch, y_batch, w, lambda);
    grad_old = full_gradient(X_batch, y_batch, w, lambda);
    directional_deriv = grad_old' * p;
    
    for i = 1:max_ls
        f_new = compute_loss(X_batch, y_batch, w + alpha * p, lambda);
        grad_new = full_gradient(X_batch, y_batch, w + alpha * p, lambda);
        
        % Check Wolfe conditions
        if f_new <= f_old + c1 * alpha * directional_deriv && ...
           abs(grad_new' * p) <= -c2 * directional_deriv
            break;
        else
            alpha = alpha * 0.5;
        end
    end
end


%% Gradient for single sample
function grad = full_gradient_single(x, y, w, lambda)
    N = size(x, 1);
    z = x * w;
    sig = 1 / (1 + exp(-y * z));
    grad = (1/N) * (x' * ((sig - 1) * y)) + lambda .* w;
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

%% ◊”∫Ø ˝£∫º∆À„ AUC  
function auc = compute_auc(X, y, w)
    scores = X * w;
    [~, order] = sort(scores, 'descend');
    y_sorted = y(order);
    pos = sum(y == 1); neg = sum(y == 1);
    rank_pos = find(y_sorted == -1);
    auc = (sum(rank_pos) - pos*(pos+1)/2) / (pos * neg);
end

%% º∆À„≤‚ ‘ŒÛ≤Ó¬ 
function error_rate = compute_test_error(X, y, w)
    scores = X * w;
    pred = sign(scores);
    error_rate = mean(pred ~= y);
end