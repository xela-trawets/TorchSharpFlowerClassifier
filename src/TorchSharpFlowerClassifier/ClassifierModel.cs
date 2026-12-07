using System.Diagnostics;

using TorchSharp;
using TorchSharp.Modules;

using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using static TorchSharp.torchvision;

namespace TorchSharpFlowerClassifier;

internal class ClassifierModel : Module<Tensor, Tensor>
{
    const string pathtoweights = "C:\\Users\\ADMIN_AlexA\\source\\repos\\TorchSharpFlowerClassifier\\src\\GUI\\resnet18_imagenet1k.dat";
    //resnet18-f37072fd.pth";
    public Module<Tensor, Tensor> FullModel { get; }
    public ClassifierModel(int numClasses = 5, torch.Device? device = null) : base(nameof(ClassifierModel))
    {
        var result = CreateTransferResNet18(weightsPath: pathtoweights, numClasses: numClasses, device: device);
        FullModel = result;
    }
    public static Module<Tensor, Tensor> CreateTransferResNet18(
        string weightsPath,
        int numClasses = 5,
        bool freezeBackbone = true,
        Device? device = null)
    {
        // 1. Load pretrained ResNet18 (skipfc: true avoids 1000-class shape mismatch)
        //    Loads ImageNet weights for all conv/bn layers and skips the 1000-class fc layer
        var baseModel = models.resnet18(
            num_classes: numClasses,
            weights_file: weightsPath,
            skipfc: true,
            device: device);

        // 2. Collect all backbone layers except the built-in "fc"
        var backboneLayers = baseModel.named_children()
            .Where(c => c.name != "fc")
            .Select(c => (c.name, (Module<Tensor, Tensor>)c.module))
            .ToList();

        var backbone = Sequential(backboneLayers);

        // 3. Freeze backbone weights if desired
        if (freezeBackbone)
        {
            foreach (var param in backbone.parameters())
            {
                param.requires_grad = false;
            }
        }

        // 4. Build your custom regularized classifier head
        var head = Sequential(
            ("flatten", Flatten()),
            ("drop", Dropout(0.4)),
            ("fc", Linear(512, numClasses))
        );

        // 5. Combine backbone + custom head into one model
        var fullModel = Sequential(
            ("backbone", backbone),
            ("head", head)
        );

        foreach (var (name, param) in fullModel.named_parameters().Where(p => p.parameter.requires_grad))
        {
            Debug.WriteLine($"Trainable: {name} | Shape: [{string.Join(", ", param.shape)}]");
        }

        if (device != null && device.type != DeviceType.CPU)
        {
            fullModel.to(device);
        }

        return fullModel;
            //foreach (var (name, param) in model.named_parameters())
            //{
            //    param.requires_grad = name.StartsWith("fc.");
            //    // Stage 2 fine-tuning: unfreeze top residual block ("layer4.") + head ("fc.")
            //    //param.requires_grad = name.StartsWith("layer4.") || name.StartsWith("fc.");
            //}
        //// Downloads and loads ImageNet-1K pretrained weights
        //var model = models.resnet18(pretrained: true);

        // Freeze convolutional backbone so early/mid filters don't overfit small datasets
        // Replace the 1000-class ImageNet head with a regularized 5-class head
        // Newly created modules automatically have requires_grad = true
    }
    private readonly Module<Tensor, Tensor> _features;
    private readonly Module<Tensor, Tensor> _classifier;

    public ClassifierModel(char dummy, int numClasses = 5, torch.Device? device = null) : base(nameof(ClassifierModel))
    {
        // Convolutional feature extractor with BatchNorm2d
        _features = Sequential(
            ("conv1", Conv2d(3, 16, kernel_size: 3, stride: 1, padding: 1, bias: false)),
            ("bn1", BatchNorm2d(16)),
            ("relu1", ReLU()),
            ("pool1", MaxPool2d(2)),

            ("conv2", Conv2d(16, 32, kernel_size: 3, stride: 1, padding: 1, bias: false)),
            ("bn2", BatchNorm2d(32)),
            ("relu2", ReLU()),
            ("pool2", MaxPool2d(2)),

            ("conv3", Conv2d(32, 64, kernel_size: 3, stride: 1, padding: 1, bias: false)),
            ("bn3", BatchNorm2d(64)),
            ("relu3", ReLU()),
            ("pool3", MaxPool2d(2)),

            ("conv4", Conv2d(64, 128, kernel_size: 3, stride: 1, padding: 1, bias: false)),
            ("bn4", BatchNorm2d(128)),
            ("relu4", ReLU()),
            ("pool4", MaxPool2d(2)),

            // Collapses [B, 128, 16, 16] -> [B, 128, 1, 1]
            ("gap", AdaptiveAvgPool2d(new long[] { 1, 1 }))
        );

        // Lightweight classifier head (~8.5K params instead of 4.2M)
        _classifier = Sequential(
            ("fc1", Linear(128, 64)),
            ("relu5", ReLU()),
            ("drop1", Dropout(0.4)),
            ("fc2", Linear(64, numClasses))
        );

        RegisterComponents();
        if (device != null && device.type != DeviceType.CPU)
        {
            this.to(device);
        }
    }
    private ClassifierModel(int dummy, int numClasses = 5, torch.Device? device = null) : base(nameof(ClassifierModel))
    {
        // Convolutional feature extractor
        _features = Sequential(
            ("conv1", Conv2d(3, 16, kernel_size: 3, stride: 1, padding: 1)),
            ("relu1", ReLU()),
            ("pool1", MaxPool2d(2)),
            ("drop1", Dropout2d(0.4)),

            ("conv2", Conv2d(16, 32, kernel_size: 3, stride: 1, padding: 1)),
            ("relu2", ReLU()),
            ("pool2", MaxPool2d(2)),
            ("drop2", Dropout2d(0.4)),

            ("conv3", Conv2d(32, 64, kernel_size: 3, stride: 1, padding: 1)),
            ("relu3", ReLU()),
            ("pool3", MaxPool2d(2)),
            ("drop3", Dropout2d(0.4)),

            ("conv4", Conv2d(64, 128, kernel_size: 3, stride: 1, padding: 1)),
            ("relu4", ReLU()),
            ("pool4", MaxPool2d(2))

        //("conv3", Conv2d(32, 128, kernel_size: 3, stride: 1, padding: 1)),
        //("relu3", ReLU()),
        //("pool3", MaxPool2d(2)),
        //("drop3", Dropout2d(0.4)),

        //("conv4", Conv2d(128, 128, kernel_size: 3, stride: 1, padding: 1)),
        //("relu4", ReLU()),
        //("pool4", MaxPool2d(2))

        //("conv5", Conv2d(128, 128, kernel_size: 3, stride: 1, padding: 1)),
        //("relu5", ReLU()),
        //("pool5", MaxPool2d(2))
        );

        // Classifier head
        _classifier = Sequential(
            ("fc1", Linear(128 * 16 * 16, 128)),
            ("relu5", ReLU()),
            ("drop4", Dropout(0.5)),

            ("fc2", Linear(128, 64)),
            ("relu6", ReLU()),
            ("drop5", Dropout(0.5)),

            ("fc3", Linear(64, numClasses))
        );

        RegisterComponents();
        if (device != null && device.type != DeviceType.CPU)
        {
            this.to(device);
        }

    }


    public override Tensor forward(Tensor x)
    {
        x = _features.forward(x);
        x = x.view(x.shape[0], -1); // flatten
        x = _classifier.forward(x);
        return x;
    }
}

