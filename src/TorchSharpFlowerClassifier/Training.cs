using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Text;

using TorchSharp;

using static TorchSharp.torch;
using static TorchSharp.torch.optim.lr_scheduler;
using static TorchSharp.torchvision;

namespace TorchSharpFlowerClassifier;

public class Training
{
    private readonly IProgress<TrainingProgress>? _progressReporter;

    public static string ModelWeightsDirectory => "ModelWeights";
    public static int ImageSize => 256;

    private int _epochs = 20;
    private int _batchSize = 64;

    // metrics
    public List<double> TrainingAccuracies { get; } = new();
    public List<double> TrainingLosses { get; } = new();
    public List<double> ValidationAccuracies { get; } = new();
    public List<double> ValidationLosses { get; } = new();



    public Training(IProgress<TrainingProgress>? progressReporter = null)
    {
        _progressReporter = progressReporter;
    }


    public void TrainAndSaveModel(string trainingDataDirectory, string modelFileName)
    {
        TrainingAccuracies.Clear();
        TrainingLosses.Clear();
        ValidationAccuracies.Clear();
        ValidationLosses.Clear();


        string modelSavePath = Path.Combine(ModelWeightsDirectory, modelFileName);
        // make folder if it doesn't exist
        if (!Directory.Exists(ModelWeightsDirectory))
        {
            Directory.CreateDirectory(ModelWeightsDirectory);
        }

        // use GPU if available, otherwise CPU
        torch.Device device = torch.CPU;
        if (torch.cuda.is_available())
        {
            device = torch.CUDA;
            Debug.WriteLine("CUDA is available. Using GPU for training.");
            _progressReporter?.Report(new TrainingProgress
            {
                EpochCompletionPercentage = 0,
                TotalCompletionPercentage = 0,
                Status = $"CUDA is available. Using GPU for training."
            });
        }
        else
        {
            Debug.WriteLine("CUDA is not available. Using CPU for training.");
            _progressReporter?.Report(new TrainingProgress
            {
                EpochCompletionPercentage = 0,
                TotalCompletionPercentage = 0,
                Status = $"CUDA is not available. Using CPU for training."
            });
        }



        var resize = transforms.Resize(ImageSize, ImageSize);
        var hflip = transforms.HorizontalFlip();
        var rotate = transforms.Rotate(10);
        var color = transforms.ColorJitter(brightness: 0.2f, contrast: 0.2f, saturation: 0.2f, hue: 0.1f);
        var contrast = transforms.AdjustContrast(1.2f);

        var transform = new ITransform[]
        {
            resize,
            hflip,
            rotate,
            color,
            contrast
        };


        using DataLoader dataLoader = new DataLoader(trainingDataDirectory, ImageSize);
        dataLoader.ShuffleSamples = true;
        Debug.WriteLine($"Found {dataLoader.Count} images belonging to {dataLoader.ClassCount} classes.");
        foreach (KeyValuePair<string, long> kvp in dataLoader.ClassToIndex)
        {
            Debug.WriteLine($"Class: {kvp.Key}, Index: {kvp.Value}");
            _progressReporter?.Report(new TrainingProgress
            {
                EpochCompletionPercentage = 0,
                TotalCompletionPercentage = 0,
                Status = $"Class: {kvp.Key}, Index: {kvp.Value}"
            });
        }


        // calculate split sizes
        int trainSize = (int)(dataLoader.Count * 0.8);
        int validationSize = (int)(dataLoader.Count * 0.15);
        int testSize = dataLoader.Count - trainSize - validationSize;
        IEnumerable<(string path, Tensor image, Tensor label)> trainSamples = dataLoader.Take(trainSize);
        IEnumerable<(string path, Tensor image, Tensor label)> valSamples = dataLoader.Skip(trainSize).Take(validationSize);
        IEnumerable<(string path, Tensor image, Tensor label)> testSamples = dataLoader.Skip(trainSize + validationSize);

        _progressReporter?.Report(new TrainingProgress
        {
            EpochCompletionPercentage = 0,
            TotalCompletionPercentage = 0,
            Status = $"Copying training data to GPU..."
        });
        try
        {
            IEnumerable<(Tensor image, Tensor label)> trainSamplesGpu = CopyToDevice(trainSamples, device)
                .ToArray();
            _progressReporter?.Report(new TrainingProgress
            {
                EpochCompletionPercentage = 0,
                TotalCompletionPercentage = 0,
                Status = $"Copying validation data to GPU..."
            });
            IEnumerable<(Tensor image, Tensor label)> valSamplesGpu = CopyToDevice(valSamples, device)
                .ToArray();
            //IEnumerable<(Tensor image, Tensor label)> testSamplesGpu = CopyToDevice(testSamples,device);

            var modelbox = new ClassifierModel(numClasses: dataLoader.ClassCount);
            var model = modelbox.FullModel;
            model.to(device);

            var lossFn = nn.CrossEntropyLoss();
            // 4. Create optimizer over trainable parameters only
            var trainableParams = model.parameters().Where(p => p.requires_grad);
            //var optimizer = torch.optim.AdamW(trainableParams, lr: 1e-3, weight_decay: 1e-2);
            var optimizer = torch.optim.AdamW(
                trainableParams,
                lr: 4e-4,
                weight_decay: 4e-3);
            //var optimizer = torch.optim.Adam(
            //    model.parameters(),
            //    lr: 0.0002,
            //    weight_decay: 1e-5
            //);

            var trainingStopwatch = Stopwatch.StartNew();

            //
            //
            //
            // epoch loop
            //
            //
            //
            double bestValLoss = double.MaxValue;
            for (int epoch = 0; epoch < _epochs; epoch++)
            {
                model.train();

                double trainLossSum = 0;
                long trainCorrect = 0;
                long trainTotal = 0;
                double trainLoss = 0;

                _progressReporter?.Report(new TrainingProgress
                {
                    EpochCompletionPercentage = 0,
                    TotalCompletionPercentage = (double)epoch / (double)_epochs * 100.0,
                    Status = $"Loading training data for epoch {epoch + 1}/{_epochs}..."
                });

                var trainBatches = BatchGpu(trainSamplesGpu, _batchSize, device, shuffle: true).ToList();
                //var trainBatches = Batch(trainSamples, _batchSize, device, shuffle: true).ToList();
                int totalBatches = trainBatches.Count;
                int totalTrainBatches = totalBatches;
                try
                {
                    // batch loop
                    for (int batchIndex = 0; batchIndex < totalBatches; batchIndex++)
                    {
                        using (var scope = torch.NewDisposeScope())
                        {
                            var (X, y) = trainBatches[batchIndex];
                            long batchCount = y.shape[0];

                            // BatchNorm2d requires > 1 sample per batch during training
                            if (batchCount < 2)
                            {
                                continue;
                            }

                            // Optional: lightweight on-the-fly horizontal flip augmentation
                            //var input = Random.Shared.NextDouble() < 0.5 ? X.flip(3) : X;

                            //var flipMask = torch.rand(
                            //    new long[] { batchCount, 1, 1, 1 },
                            //    device: X.device
                            //).lt(0.5);

                            //var flipped = X.flip(3);
                            //var input = torch.where(flipMask, flipped, X);


                            var input0 = X.clone();
                            using var flipIdx = torch.rand(new long[] { batchCount }, device: X.device)
                                .lt(0.5)
                                .nonzero()
                                .squeeze(1);

                            if (flipIdx.numel() > 0)
                            {
                                input0[flipIdx] = input0[flipIdx].flip(3);
                            }

                            var input = RandomPadCropBatch(input0);
                            input = RandomBrightnessContrastBatch(input);

                            var yPred = model.forward(input);
                            //var loss = lossFn.forward(yPred, y);
                            var loss = LabelSmoothedCrossEntropy(yPred, y, smoothing: 0.1f);

                            optimizer.zero_grad();
                            loss.backward();
                            //
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0);
                            optimizer.step();

                            // Read scalar once to avoid 3x CPU-GPU sync stalls
                            float batchLoss = loss.ToSingle();
                            trainLoss += batchLoss;
                            trainLossSum += batchLoss * batchCount;

                            var predicted = yPred.argmax(1);
                            trainTotal += batchCount;
                            trainCorrect += predicted.eq(y).sum().ToInt64();
                            //
                            double epochPct = (double)(batchIndex + 1) / totalBatches * 100.0;
                            Debug.WriteLine($"  Training: {batchIndex + 1}/{totalBatches} batches | Loss: {batchLoss:F4}");
                            _progressReporter?.Report(new TrainingProgress
                            {
                                EpochCompletionPercentage = epochPct,
                                TotalCompletionPercentage = (epoch + (batchIndex + 1.0) / totalBatches) / _epochs * 100.0,
                                Status = $"  Training: {batchIndex + 1}/{totalBatches} batches | Loss: {batchLoss:F4}",
                                IsBatchUpdate = true
                            });
                        }
                    }
                }
                finally
                {
                    foreach (var (X, y) in trainBatches)
                    {
                        X.Dispose();
                        y.Dispose();
                    }
                }
                double avgTrainLoss = trainTotal > 0 ? trainLossSum / trainTotal : 0;
                double trainAccuracy = trainTotal > 0 ? 100.0 * trainCorrect / trainTotal : 0;
                // ---------------- validation for this epoch ----------------

                model.eval();

                double valLoss = 0;
                double valLossSum = 0;
                long valCorrect = 0;
                long valTotal = 0;

                _progressReporter?.Report(new TrainingProgress
                {
                    EpochCompletionPercentage = 0,
                    TotalCompletionPercentage = (double)epoch / (double)_epochs * 100.0,
                    Status = $"Loading validation data for epoch {epoch + 1}/{_epochs}..."
                });
                var valBatches = BatchGpu(valSamplesGpu, _batchSize, device).ToList();
                //var valBatches = BatchGpu(valSamplesGpu, _batchSize, device).ToList();
                int totalValBatches = valBatches.Count;

                try
                {
                    using (torch.no_grad())
                    {
                        for (int batchIndex = 0; batchIndex < totalValBatches; batchIndex++)
                        {
                            using (var scope = torch.NewDisposeScope())
                            {
                                var (X, y) = valBatches[batchIndex];
                                long batchCount = y.shape[0];

                                var yPred = model.forward(X);
                                var loss = lossFn.forward(yPred, y);

                                valLoss += loss.ToSingle();
                                valLossSum += loss.ToSingle() * batchCount;

                                var predicted = yPred.argmax(1);
                                valTotal += y.shape[0];
                                valCorrect += predicted.eq(y).sum().ToInt64();

                                Debug.WriteLine($"  Validation: {batchIndex + 1}/{totalValBatches} batches");
                                _progressReporter?.Report(new TrainingProgress
                                {
                                    EpochCompletionPercentage = (double)(batchIndex + 1) / totalValBatches * 100.0,
                                    TotalCompletionPercentage = (double)epoch / (double)_epochs * 100.0,
                                    Status = $"  Validation: {batchIndex + 1}/{totalValBatches} batches",
                                    IsBatchUpdate = true
                                });
                            }
                        }
                    }
                }
                finally
                {
                    foreach (var (X, y) in valBatches)
                    {
                        X.Dispose();
                        y.Dispose();
                    }
                }
                double avgValLoss = valTotal > 0 ? valLossSum / valTotal : 0;
                double valAccuracy = valTotal > 0 ? 100.0 * valCorrect / valTotal : 0;
                double avgValLossOG = valLoss / totalValBatches;
                double valAccuracyOG = 100.0 * valCorrect / valTotal;

                //double avgTrainLoss = trainLoss / totalTrainBatches;

                //double trainAccuracy = 100.0 * trainCorrect / trainTotal;

                TrainingLosses.Add(avgTrainLoss);
                ValidationLosses.Add(avgValLoss);
                TrainingAccuracies.Add(trainAccuracy);
                ValidationAccuracies.Add(valAccuracy);

                //// Step LR scheduler and checkpoint best generalizing weights
                //scheduler.step(); // or scheduler.step(avgValLoss) for ReduceLROnPlateau
                //if (avgValLoss < bestValLoss)
                //{
                //    bestValLoss = avgValLoss;
                //    model.save("best_classifier_model.pt");
                //}
                // ETA calculation
                double elapsedSeconds = trainingStopwatch.Elapsed.TotalSeconds;
                double avgEpochSeconds = elapsedSeconds / (epoch + 1);
                int remainingEpochs = _epochs - (epoch + 1);
                double etaSeconds = remainingEpochs * avgEpochSeconds;

                int etaMinutes = (int)(etaSeconds / 60);
                int etaHours = etaMinutes / 60;
                etaMinutes %= 60;

                var eta = TimeSpan.FromSeconds(etaSeconds);

                string updateMessage =
                    $"{DateTime.Now.ToString("HH:mm:ss")} | " +
                    $"Epoch {epoch + 1}/{_epochs} | " +
                    $"Train Loss: {avgTrainLoss:F4} | Val Loss: {avgValLoss:F4} | " +
                    $"Train Acc: {trainAccuracy:F2}% | Val Acc: {valAccuracy:F2}% | " +
                    $"ETA: {eta:hh\\:mm\\:ss} | Avg epoch: {avgEpochSeconds:F1}s"
                ;

                Debug.WriteLine(updateMessage);
                _progressReporter?.Report(new TrainingProgress
                {
                    EpochCompletionPercentage = 100.0,
                    TotalCompletionPercentage = (double)(epoch + 1) / _epochs * 100.0,
                    Status = updateMessage
                });

            }

            // test 
            model.eval();

            double testLossSum = 0;
            long testCorrect = 0;
            long testTotal = 0;

            using (torch.no_grad())
            {
                foreach (var (X, y) in Batch(testSamples, _batchSize, device))
                {
                    using (X)
                    using (y)
                    using (var scope = torch.NewDisposeScope())
                    {
                        long batchCount = y.shape[0];
                        var yPred = model.forward(X);
                        var loss = lossFn.forward(yPred, y);

                        testLossSum += loss.ToSingle() * batchCount;

                        var predicted = yPred.argmax(1);
                        testCorrect += predicted.eq(y).sum().ToInt64();
                        testTotal += batchCount;
                    }
                }
            }

            if (testTotal == 0)
            {
                throw new InvalidOperationException("The test set is empty.");
            }

            double testAccuracy = 100.0 * testCorrect / testTotal;
            double avgTestLoss = testLossSum / testTotal;

            Debug.WriteLine($"Test Loss: {avgTestLoss:F4}");
            Debug.WriteLine($"Test Accuracy: {testAccuracy:F2}%");


            // save the model
            model.save(modelSavePath);
        }
        finally
        {
            foreach (var (_, X, y) in ImageCache.Values)
            {
                X.Dispose();
                y.Dispose();
            }
            ImageCache.Clear();
        }
    }

    /// <summary>
    /// Computes Cross-Entropy Loss with label smoothing on GPU tensors.
    /// logits: [B, numClasses], targets: [B] (Int64 class indices).
    /// Must be called inside a torch.NewDisposeScope().
    /// </summary>
    public static torch.Tensor LabelSmoothedCrossEntropy(
        torch.Tensor logits,
        torch.Tensor targets,
        float smoothing = 0.1f,
        torch.Tensor? weight = null)
    {
        long numClasses = logits.shape[1];
        var logProbs = torch.nn.functional.log_softmax(logits, dim: 1);

        // 1. Standard negative log-likelihood term for the target class: (1 - smoothing) * NLL
        var nllLoss = torch.nn.functional.nll_loss(
            logProbs,
            targets,
            weight: weight,
            reduction: torch.nn.Reduction.Mean);

        // 2. Uniform smoothing penalty across all classes: -smoothing * mean(logProbs)
        var smoothLoss = -logProbs.mean();

        return (1.0f - smoothing) * nllLoss + smoothing * smoothLoss;
    }

    /// <summary>
    /// Normalizes a [B, 3, H, W] tensor in [0.0, 1.0] using ImageNet mean and std.
    /// Must be called inside a torch.NewDisposeScope().
    /// </summary>
    public static torch.Tensor NormalizeImageNet(torch.Tensor x)
    {
        var mean = torch.tensor(new float[] { 0.485f, 0.456f, 0.406f }, dtype: x.dtype, device: x.device)
            .view(1, 3, 1, 1);
        var std = torch.tensor(new float[] { 0.229f, 0.224f, 0.225f }, dtype: x.dtype, device: x.device)
            .view(1, 3, 1, 1);

        return (x - mean) / std;
    }

    /// <summary>
    /// Applies independent random pad-and-crop translation per image in a [B, C, H, W] GPU batch.
    /// Must be called inside a torch.NewDisposeScope().
    /// </summary>
    public static torch.Tensor RandomPadCropBatch(
        torch.Tensor x,
        int pad = 32,
        PaddingModes padMode = PaddingModes.Reflect)
    {
        long b = x.shape[0];
        long c = x.shape[1];
        long h = x.shape[2];
        long w = x.shape[3];

        // Pad [left, right, top, bottom] -> [B, C, H + 2*pad, W + 2*pad]
        // Reflect padding avoids harsh black borders at image edges
        var padded = torch.nn.functional.pad(
            x,
            new long[] { pad, pad, pad, pad },
            mode: padMode);

        var output = torch.empty_like(x);
        int maxOffset = 2 * pad + 1;

        for (long i = 0; i < b; i++)
        {
            long top = Random.Shared.Next(0, maxOffset);
            long left = Random.Shared.Next(0, maxOffset);

            // Slice [i, :, top..(top+h), left..(left+w)] directly on GPU
            output[i] = padded[
                torch.TensorIndex.Single(i),
                torch.TensorIndex.Colon,
                torch.TensorIndex.Slice(top, top + h),
                torch.TensorIndex.Slice(left, left + w)];
        }

        return output;
    }

    /// <summary>
    /// Applies independent per-image random brightness and contrast jitter on a [B, C, H, W] GPU tensor.
    /// Assumes pixel values are scaled in [0, 1] (or normalized around 0; see clamping note below).
    /// Must be called inside a torch.NewDisposeScope().
    /// </summary>
    public static torch.Tensor RandomBrightnessContrastBatch(
        torch.Tensor x,
        float brightness = 0.2f,
        float contrast = 0.2f,
        bool clampToUnitRange = true)
    {
        long b = x.shape[0];
        var device = x.device;
        var dtype = x.dtype;

        // Per-image factors of shape [B, 1, 1, 1] for broadcasting across [C, H, W]
        var bFactor = 1.0f + (torch.rand(new long[] { b, 1, 1, 1 }, dtype: dtype, device: device) * 2f - 1f) * brightness;
        var cFactor = 1.0f + (torch.rand(new long[] { b, 1, 1, 1 }, dtype: dtype, device: device) * 2f - 1f) * contrast;

        torch.Tensor ApplyBrightness(torch.Tensor img) => img * bFactor;

        torch.Tensor ApplyContrast(torch.Tensor img)
        {
            // Per-image grayscale luminance mean (ITU-R BT.601 weights) -> shape [B, 1, 1, 1]
            torch.Tensor grayMean;
            if (img.shape[1] == 3)
            {
                var r = img.select(1, 0);
                var g = img.select(1, 1);
                var bl = img.select(1, 2);
                var gray = 0.2989f * r + 0.5870f * g + 0.1140f * bl;
                grayMean = gray.mean(new long[] { 1, 2 }).view(b, 1, 1, 1);
            }
            else
            {
                grayMean = img.mean(new long[] { 1, 2, 3 }, keepdim: true);
            }

            return img * cFactor + grayMean * (1.0f - cFactor);
        }

        // Randomize order (50% brightness->contrast, 50% contrast->brightness) without host sync
        var orderMask = torch.rand(new long[] { b, 1, 1, 1 }, device: device).lt(0.5f);
        var bc = ApplyContrast(ApplyBrightness(x));
        var cb = ApplyBrightness(ApplyContrast(x));
        var outTensor = torch.where(orderMask, bc, cb);

        return clampToUnitRange ? outTensor.clamp(0.0f, 1.0f) : outTensor;
    }
    private static IEnumerable<(Tensor X, Tensor y)> Batch(
        IEnumerable<(string path, Tensor image, Tensor label)> data,
        int batchSize,
        Device device,
        bool shuffle = false)
    {
        var enumerator = shuffle ? data.OrderBy(_ => Guid.NewGuid()).GetEnumerator() : data.GetEnumerator();

        while (true)
        {
            var batchImages = new List<Tensor>();
            var batchLabels = new List<Tensor>();

            for (int i = 0; i < batchSize && enumerator.MoveNext(); i++)
            {
                var (path, image, label) = enumerator.Current;
                batchImages.Add(image);
                batchLabels.Add(label);
            }

            if (batchImages.Count == 0) yield break;

            yield return (
                torch.stack(batchImages.ToArray()).to(device),
                torch.stack(batchLabels.ToArray()).to(device)
            );
        }
    }
    private static IEnumerable<(Tensor X, Tensor y)> BatchGpu(
        IEnumerable<(Tensor image, Tensor label)> data,
        int batchSize,
        Device device,
        bool shuffle = false)
    {
        var enumerator = shuffle ? data.OrderBy(_ => Guid.NewGuid()).GetEnumerator() : data.GetEnumerator();

        while (true)
        {
            var batchImages = new List<Tensor>();
            var batchLabels = new List<Tensor>();

            for (int i = 0; i < batchSize && enumerator.MoveNext(); i++)
            {
                var (image, label) = enumerator.Current;
                batchImages.Add(image);
                batchLabels.Add(label);
            }

            if (batchImages.Count == 0) yield break;

            //toarray not needed here list will do
            yield return (
                torch.stack(batchImages.ToArray()),
                torch.stack(batchLabels.ToArray())
            );
        }
    }

    private ConcurrentDictionary<string, (string, Tensor, Tensor)> ImageCache
    {
        get => field;//?? throw new Exception("ImageCache is not initialized- maybe disposed.")
        set;
    } = //[with(StringComparer.OrdinalIgnoreCase)];
        new ConcurrentDictionary<string, (string, Tensor, Tensor)>
        (StringComparer.OrdinalIgnoreCase);

    private readonly Lock _lock = new();
    private (string path, Tensor image, Tensor label) GetGpuSample(
        (string path, Tensor image, Tensor label) sample,
        Device device)
    {
        //check for disposal
        //enumeration in flight after disposal is not allowed
        lock (_lock)
        {
            //            if (_disposed) throw new ObjectDisposedException(nameof(DataLoader));
            return ImageCache.GetOrAdd(sample.path, path =>
            {
                Tensor gpuImage = sample.image.to(device);
                Tensor gpuLabel = sample.label.to(device);
                (string path, Tensor image, Tensor label) result
                = (sample.path, gpuImage, gpuLabel);
                return result;
            });
        }
    }
    private IEnumerable<(Tensor X, Tensor y)> CopyToDevice(
        IEnumerable<(string path, Tensor image, Tensor label)> data,
        Device device)
    {
        var enumerator = data.GetEnumerator();

        //while (true)
        //{
        //var batchImages = new List<Tensor>();
        //var batchLabels = new List<Tensor>();

        for (int i = 0; enumerator.MoveNext(); i++)
        {
            var sample = enumerator.Current;
            //batchImages.Add(image);
            //batchLabels.Add(label);
            var gpuSample = GetGpuSample(sample, device);
            yield return (gpuSample.image, gpuSample.label);
        }

        //if (batchImages.Count == 0) yield break;

        //yield return (
        //    torch.stack(batchImages.ToArray()).to(device),
        //    torch.stack(batchLabels.ToArray()).to(device)
        //);
        //}
    }



}
