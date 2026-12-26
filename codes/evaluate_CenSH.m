function [eva, HCenter] = evaluate_CenSH(DATAChunk,param)
% Evaluate image-to-text and text-to-image retrieval after each update.
    param.alpha = 1;
    param.beta = 1;
    param.num_anchor = 50;
    param.iter = 3;
    param.xi = 1;
    param.lambdas = [0.4 0.3 0.2 0.1];
    param.lambda = param.lambdas(log2(param.nbits)-3);
    if contains(param.db_name,'IAPRTC')
        param.beta = param.beta/100;
        param.iter = 20;
    end

    eva = cell(param.nchunks,1);
    LChunk = cell(param.nchunks,1);
    BChunk = {};
    Aux = {0,0;0,0};
    for t = 1:param.nchunks
        rng('default'); rng(param.seed);
        param.chunki = t;
        chunk = DATAChunk{t};
        LChunk{t} = chunk.LTrain;
        info.trainT0 = 0;
        if t == 1
            timer = tic;
            HCenter = hash_centers(param.nbits,param.k);
            info.trainT0 = toc(timer);
        end

        timer = tic;
        [BChunk,XW,YW,Aux] = train_CenSH(chunk.XTrain,chunk.YTrain,...
            LChunk,BChunk,Aux,HCenter,param);
        info.trainT = toc(timer);

        timer = tic;
        B = cell2mat(BChunk);
        info.updateT = toc(timer);
        timer = tic;
        BxTest = sign(chunk.XTest*XW);
        ByTest = sign(chunk.YTest*YW);
        info.compressT = toc(timer);

        [info.Image_VS_Text_MAP,tx] = retrieval_map(BxTest,B,chunk,param.top_N);
        [info.Text_VS_Image_MAP,ty] = retrieval_map(ByTest,B,chunk,param.top_N);
        info.testT = tx+ty;
        info.param = param;
        eva{t} = info;
        fprintf('Round %2d/%d  I2T MAP %.4f  T2I MAP %.4f  Train %.3f s\n',...
            t,param.nchunks,info.Image_VS_Text_MAP,info.Text_VS_Image_MAP,...
            info.trainT0+info.trainT);
    end
end

function [score,elapsed] = retrieval_map(query,database,chunk,top_N)
    timer = tic;
    DHamm = hammingDist(compactbit(query>=0),compactbit(database>=0));
    elapsed = toc(timer);
    [~,orderH] = sort(DHamm,2);
    score = mAP(orderH',chunk.LBase,chunk.LTest,top_N);
end
