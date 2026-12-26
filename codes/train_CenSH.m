function [BChunk, XW, YW, Aux] = train_CenSH(X, Y, LChunk, BChunk, Aux, HCenter, param)
% Process one chunk. Only codes, labels and projection statistics persist.
    t = param.chunki;
    L = LChunk{t};
    H = HCenter(1:size(L,2),:);
    if t == 1
        BChunk = initial_codes(L,H,param);
    else
        BChunk = incremental_codes(LChunk,BChunk,H,param);
    end
    [XW,YW,Aux] = update_projections(X,Y,BChunk{t},Aux,param);
end

%% hash code
function BB = initial_codes(L, H, param)
    % parameters
    nbits = param.nbits;
    num_anchor = param.num_anchor;
    lambda = param.lambda;
    alpha = param.alpha;
    beta = param.beta;

    %% get the dimensions of features
    n = size(L,1);

    %% initialization
    B = sign(randn(n, nbits));

    %% iterative optimization
    for i = 1:7
        for iter = 1:param.iter
            Ss = randperm(n, num_anchor);

            S = zeros(n,num_anchor);
            S(L * L(Ss,:)' > 0) = 1;
            B = updateB0(nbits, lambda, alpha,beta, B, B(Ss,:), S, L, H);
        end
    end

    BB{1,1} = B;

end

function newB = updateB0(nbits, lambda, alpha,beta, newB, newBa, Snn, L, H)
    n = size(newB,1);
    na = size(newBa,1);
    nc = size(L,2);
    for k = 1: nbits
        THETA = lambda * newB * newBa';
        Cnn = 1 ./ (1+exp(-THETA));
        Bak = newBa(:,k)';
        p = lambda * (Snn-Cnn) .* repmat(Bak,n,1) * ones(na,1) + lambda^2*na/4 * newB(:,k);

        OMEGA = lambda * newB * H';
        Cnn = 1 ./ (1+exp(-OMEGA));
        Hk = H(:,k)';
        p3 = lambda * (L-Cnn) .* repmat(Hk,n,1) * ones(nc,1) + lambda^2*nc/4 * newB(:,k);

        newB(:,k) = sign(alpha*p + beta*p3 + eps);
    end
end

function BB = incremental_codes(LChunk,BB,H,param)
    % parameters
    nbits = param.nbits;
    num_anchor = param.num_anchor;
    lambda = param.lambda;
    alpha = param.alpha;
    beta = param.beta;
    chunki = param.chunki;

    L = LChunk{chunki,:};

    %% get the dimensions of features
    n = size(L,1);
    c = size(L,2);

    %% initialization
    B = sign(randn(n, nbits));

    %% iterative optimization
    for j = 1:7
        for iter = 1:param.iter
            chunk_size = size(L,1);
            Ss = randperm(chunk_size, num_anchor);

            % Preserve the experimental RNG sequence before filling anchor rows.
            oL = randn((chunki-1)*num_anchor, c);
            oB = randn((chunki-1)*num_anchor, nbits);

            for i = 1:chunki-1
                LChunk{i,1} = [LChunk{i,1},zeros(size(LChunk{i,1},1),size(L,2)-size(LChunk{i,1},2))];
                tL = cell2mat(LChunk(i,:));
                tB = cell2mat(BB(i,1));
                oL((i-1)*num_anchor+1:i*num_anchor,:) = tL(Ss,:);
                oB((i-1)*num_anchor+1:i*num_anchor,:) = tB(Ss,:);
            end

            Sno = zeros(n,(chunki-1)*num_anchor);
            Sno(L * oL' > 0) = 1;
            B = updateB(nbits, lambda, alpha,beta, B, oB, Sno, L, H);

            BB{chunki,1} = B;
        end
    end

    BB{chunki,1} = B;
end

function newB = updateB(nbits, lambda, alpha,beta, newB, oldB, Sno, L, H)
    n = size(newB,1);
    on = size(oldB,1);
    nc = size(L,2);
    for k = 1: nbits

        PHI = lambda * newB * oldB';
        Cno = 1 ./ (1+exp(-PHI));
        oBk = oldB(:,k)';
        p1 = lambda * (Sno-Cno) .* repmat(oBk,n,1) * ones(on,1) + (lambda^2*on/4) * newB(:,k);

        OMEGA = lambda * newB * H';
        Cnn = 1 ./ (1+exp(-OMEGA));
        Hk = H(:,k)';
        p3 = lambda * (L-Cnn) .* repmat(Hk,n,1) * ones(nc,1) + lambda^2*nc/4 * newB(:,k);

        newB(:,k) = sign(alpha*p1 + beta*p3 + eps);
    end
end

%% hash function
function [XW,YW,Aux] = update_projections(XTrain_new,YTrain_new,B_new,Aux,param)

    xi = param.xi;
    if isfield(param, 'xi2')
        xi2 = param.xi2;
    else
        xi2 = xi;
    end

    Aux{1,1} = Aux{1,1}+XTrain_new'*XTrain_new;
    Aux{1,2} = Aux{1,2}+XTrain_new'*B_new;
    XW = (Aux{1,1}+xi*eye(size(XTrain_new,2))) \ Aux{1,2};

    Aux{2,1} = Aux{2,1}+YTrain_new'*YTrain_new;
    Aux{2,2} = Aux{2,2}+YTrain_new'*B_new;
    YW = (Aux{2,1}+xi2*eye(size(YTrain_new,2))) \ Aux{2,2};
end
