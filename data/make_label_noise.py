import numpy as np
import os
from hashlib import sha1

import torch
from scipy import stats
from scipy.special import softmax

from option import args

norm_std = 0.1 

def v6_get_noisy_label(n, dataset, labels):
    """
    Gera ruído instance-dependent / ILN.

    Versão ajustada para também funcionar com PathMNIST:
    - infere automaticamente o número de classes a partir dos labels;
    - infere automaticamente o feature_size a partir de dataset.data;
    - mantém compatibilidade com CIFAR, MNIST, SVHN e News.
    """

    # Converte labels para numpy, preservando os labels originais
    if isinstance(labels, torch.Tensor):
        labels_np = labels.detach().cpu().numpy().reshape(-1).astype(int)
    else:
        labels_np = np.asarray(labels).reshape(-1).astype(int)

    # Número de classes inferido automaticamente.
    # PathMNIST tem labels de 0 a 8, então label_num = 9.
    label_num = int(labels_np.max()) + 1

    os.makedirs(f'{args.data_path}', exist_ok=True)
    file_path = f"{args.data_path}/v6_{args.dataset}_labels_{n}_{args.seed}.npy"
    print(file_path)

    if os.path.exists(file_path):
        new_label = np.load(file_path)

    else:
        from math import inf

        P = []

        # Inferência automática do tamanho da feature.
        # Para PathMNIST, dataset.data deve ter shape [N, 28, 28, 3],
        # então feature_size = 28 * 28 * 3 = 2352.
        if hasattr(dataset, "data"):
            feature_size = int(np.prod(dataset.data.shape[1:]))
        elif args.dataset == 'mnist':
            feature_size = 28 * 28
        elif args.dataset.startswith('cifar'):
            feature_size = 3 * 32 * 32
        elif args.dataset.startswith('svhn'):
            feature_size = 3 * 32 * 32
        elif args.dataset.startswith('news'):
            feature_size = 300
        else:
            raise ValueError(
                f"Não foi possível inferir feature_size para dataset={args.dataset}. "
                f"Adicione dataset.data ou defina manualmente."
            )

        print(f"[ILN] dataset={args.dataset}, label_num={label_num}, feature_size={feature_size}")

        flip_distribution = stats.truncnorm(
            (0 - n) / norm_std,
            (1 - n) / norm_std,
            loc=n,
            scale=norm_std
        )

        flip_rate = flip_distribution.rvs(len(labels_np))

        labels_tensor = torch.LongTensor(labels_np).to(args.device)

        W = np.random.randn(label_num, feature_size, label_num)
        W = torch.FloatTensor(W).to(args.device)

        for i, (x, y, idx) in enumerate(dataset):
            x = x.to(args.device)

            y = int(y)

            A = x.view(1, -1).mm(W[y]).squeeze(0)
            A[y] = -inf
            A = flip_rate[i] * torch.softmax(A, dim=0)
            A[y] += 1 - flip_rate[i]

            P.append(A)

        P = torch.stack(P, 0).cpu().numpy()

        classes = list(range(label_num))
        new_label = [np.random.choice(classes, p=P[i]) for i in range(len(dataset))]
        new_label = np.array(new_label).astype(int)

        np.save(file_path, new_label)

        print(f'noise rate = {(new_label != labels_np).mean()}')

        record = [[0 for _ in range(label_num)] for _ in range(label_num)]

        for a, b in zip(labels_np, new_label):
            a, b = int(a), int(b)
            record[a][b] += 1

        print('****************************************')
        print('following is flip percentage:')

        for i in range(label_num):
            sum_i = sum(record[i])
            for j in range(label_num):
                if sum_i == 0:
                    print(f"{0.0: .2f}", end='\t')
                else:
                    print(f"{record[i][j] / sum_i: .2f}", end='\t')
            print()

        pidx = np.random.choice(range(P.shape[0]), min(1000, P.shape[0]), replace=False)
        cnt = 0
        for i in range(len(pidx)):
            if labels_np[pidx[i]] == 0:
                a = P[pidx[i], :]
                for j in range(label_num):
                    print(f"{a[j]:.2f}", end="\t")
                print()
                cnt += 1
            if cnt >= 10:
                break

    return torch.LongTensor(new_label)


# basic function
def multiclass_noisify(y, P, random_state):
    """ Flip classes according to transition probability matrix T.
    It expects a number between 0 and the number of classes - 1.
    """
    y = y.cpu().numpy()
    print(np.max(y), P.shape[0])
    assert P.shape[0] == P.shape[1]
    assert np.max(y) < P.shape[0]

    # row stochastic matrix
    from numpy.testing import assert_array_almost_equal
    assert_array_almost_equal(P.sum(axis=1), np.ones(P.shape[1]))
    assert (P >= 0.0).all()

    m = y.shape[0]
    print(m)
    new_y = y.copy()
    flipper = np.random.RandomState(random_state)
    l = [i for i in range(P.shape[0])]
    for idx in np.arange(m):
        i = y[idx]
        # draw a vector with only an 1
        # flipped = flipper.multinomial(1, P[i, :][0], 1)[0]
        # new_y[idx] = np.where(flipped == 1)[0]
        new_y[idx] = np.random.choice(l, p=P[i])
    return new_y


# noisify_pairflip call the function "multiclass_noisify"
def noisify_pairflip(y_train, noise, random_state=None, nb_classes=10):
    """mistakes:
        flip in the pair
    """
    P = np.eye(nb_classes)
    n = noise
    np.random.seed(args.seed)

    if n > 0.0:
        # 0 -> 1
        P[0, 0], P[0, 1] = 1. - n, n
        for i in range(1, nb_classes - 1):
            P[i, i], P[i, i + 1] = 1. - n, n
        P[nb_classes - 1, nb_classes - 1], P[nb_classes - 1, 0] = 1. - n, n

        y_train_noisy = multiclass_noisify(y_train, P=P,
                                           random_state=random_state)
        y_train_noisy = torch.from_numpy(y_train_noisy)
        actual_noise = (y_train_noisy != y_train).float().mean()
        assert actual_noise > 0.0
        print('Actual noise %.2f' % actual_noise)
        y_train = y_train_noisy
    print(P)

    return y_train, actual_noise


def noisify_multiclass_symmetric(y_train, noise, random_state=None, nb_classes=10):
    """mistakes:
        flip in the symmetric way
    """
    P = np.ones((nb_classes, nb_classes))
    n = noise
    P = (n / (nb_classes - 1)) * P
    np.random.seed(args.seed)
    if n > 0.0:
        # 0 -> 1
        P[0, 0] = 1. - n
        for i in range(1, nb_classes - 1):
            P[i, i] = 1. - n
        P[nb_classes - 1, nb_classes - 1] = 1. - n

        y_train_noisy = multiclass_noisify(y_train, P=P,
                                           random_state=random_state)
        y_train_noisy = torch.from_numpy(y_train_noisy)
        actual_noise = (y_train_noisy != y_train).float().mean()
        assert actual_noise > 0.0
        print('Actual noise %.2f' % actual_noise)
        y_train = y_train_noisy
    print(P)

    return y_train, actual_noise


def noisify(nb_classes=10, train_labels=None):
    noise_rate = args.noise_rate / 100
    print(noise_rate)
    train_labels = torch.LongTensor(train_labels)
    if args.noise_type == 'pairflip':
        train_noisy_labels, actual_noise_rate = noisify_pairflip(train_labels, noise_rate,
                                                                 nb_classes=nb_classes)
    if args.noise_type == 'symmetric':
        train_noisy_labels, actual_noise_rate = noisify_multiclass_symmetric(train_labels, noise_rate,
                                                                             nb_classes=nb_classes)
    return train_noisy_labels, actual_noise_rate
