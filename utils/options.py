from argparse import ArgumentParser
import logging as logger


def get_args():
    parser = ArgumentParser()
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--test_data_path', type=str, default='./jsons/GenImage_test.json', help='path to test data')
    parser.add_argument('--pretrained_path', type=str, default='', help='path to pretrained model')
    parser.add_argument('--test_bs', type=int, default=32, help='batch size for testing')
    parser.add_argument('--num_workers', type=int, default=4, help='num of workers for dataloader')

    opt = parser.parse_args()

    def print(opt):
        logger.info('------------ Options -------------')
        for k, v in vars(opt).items():
            logger.info(f'{str(k):>20}, {str(v):>20}')
        logger.info('-------------- End ----------------')
    print(opt)
    return opt