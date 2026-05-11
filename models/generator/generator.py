import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utils.misc import weights_init
from models.generator.cfa import CFA
from models.generator.bigff import BiGFF
from models.generator.pconv import PConvBNActiv
from models.generator.projection import Feature2Structure, Feature2Texture
from Transformer.transformer_function import *
from Transformer import transformer_function
def define_T():
    """Create a transformer"""
    # if "original" in opt.netT:
    #     e_d_f = int(opt.ngf * (2 ** opt.n_layers_G))
    #     net = transformer_function.Transformer(e_d_f, opt.embed_dim, e_d_f, kernel=opt.kernel_T,
    #                 n_encoders=opt.n_encoders, n_decoders=opt.n_decoders, embed_type=opt.embed_type)
    # e_d_f = int(32 * (2 ** 3))
    e_d_f = int(256 )
    net = transformer_function.Transformer(e_d_f, 256, e_d_f, kernel=1,
                                           n_encoders=12, n_decoders=0,
                                       embed_type='learned')

    return net
def define_E():
    """Create a encoder"""
    # if 'diff' in opt.netE:
    #     net = base_function.DiffEncoder(3, opt.ngf, opt.kernel_E, opt.embed_dim, opt.n_layers_G, opt.num_res_blocks,
    #                                     activation=opt.activation, norm=opt.norm, use_attn=opt.attn_E)
    # else 'linear' in opt.netE:
    net = base_function.LinearEncoder(3, 1, 256)

    return base_function.init_net(net, 'kaiming', 0.02, initialize_weights=('style' not in 'diff'))
class Generator(nn.Module):

    def __init__(self, image_in_channels=3, edge_in_channels=2, out_channels=3, init_weights=True):
        super(Generator, self).__init__()

        self.freeze_ec_bn = False
        self.transforme = define_T()
        self.netE=define_E()
        # ##TODO: directly use the provided color palette provided by OpenAI. [√]
        # C = np.load('E:\\dcc\\CTSGD\\CTSDG-main-root - transformLayer\\Transformer\\kmeans_centers.npy')  ## [0,1]
        # C = np.rint(127.5 * (C + 1.0))
        # C = torch.from_numpy(C)
        # # model_config = GPTConfig(C.size(0), 32*32,
        # #                          embd_pdrop=0.0, resid_pdrop=0.0,
        # #                          attn_pdrop=0.0, n_layer=opts.n_layer, n_head=opts.n_head,
        # #                          n_embd=opts.n_embd, BERT=opts.BERT, use_gelu2=opts.GELU_2,
        # #                          dynamic_weight=opts.dynamic_weight)
        # model_config = GPTConfig(C.size(0), 32*32,
        #                          embd_pdrop=0.0, resid_pdrop=0.0,
        #                          attn_pdrop=0.0, n_layer=1, n_head=2,
        #                          n_embd=opts.n_embd, BERT=opts.BERT, use_gelu2=opts.GELU_2,
        #                          dynamic_weight=opts.dynamic_weight)



        # -----------------------
        ## Original n_layer=12, n_head=8, n_embd=256
        # -----------------------
        # self.transformer=GPT(model_config)
        # -----------------------
        # texture encoder-decoder
        # -----------------------
        self.ec_texture_1 = PConvBNActiv(image_in_channels, 64, bn=False, sample='down-7')
        self.ec_texture_2 = PConvBNActiv(64, 128, sample='down-5')
        self.ec_texture_3 = PConvBNActiv(128, 256, sample='down-5')
        self.ec_texture_4 = PConvBNActiv(256, 512, sample='down-3')
        self.ec_texture_5 = PConvBNActiv(512, 512, sample='down-3')
        self.ec_texture_6 = PConvBNActiv(512, 512, sample='down-3')
        self.ec_texture_7 = PConvBNActiv(512, 512, sample='down-3')

        self.dc_texture_7 = PConvBNActiv(512 + 512, 512, activ='leaky')
        self.dc_texture_6 = PConvBNActiv(512 + 512, 512, activ='leaky')
        self.dc_texture_5 = PConvBNActiv(512 + 512, 512, activ='leaky')
        self.dc_texture_4 = PConvBNActiv(512 + 256, 256, activ='leaky')
        self.dc_texture_3 = PConvBNActiv(256 + 128, 128, activ='leaky')
        self.dc_texture_2 = PConvBNActiv(128 + 64, 64, activ='leaky')
        self.dc_texture_1 = PConvBNActiv(64 + out_channels, 64, activ='leaky')


        # -------------------------
        # structure encoder-decoder
        # -------------------------
        self.ec_structure_1 = PConvBNActiv(edge_in_channels, 64, bn=False, sample='down-7')
        self.ec_structure_2 = PConvBNActiv(64, 128, sample='down-5')
        self.ec_structure_3 = PConvBNActiv(128, 256, sample='down-5')
        self.ec_structure_4 = PConvBNActiv(256, 512, sample='down-3')
        self.ec_structure_5 = PConvBNActiv(512, 512, sample='down-3')
        self.ec_structure_6 = PConvBNActiv(512, 512, sample='down-3')
        self.ec_structure_7 = PConvBNActiv(512, 512, sample='down-3')

        self.dc_structure_7 = PConvBNActiv(512 + 512, 512, activ='leaky')
        self.dc_structure_6 = PConvBNActiv(512 + 512, 512, activ='leaky')
        self.dc_structure_5 = PConvBNActiv(512 + 512, 512, activ='leaky')
        self.dc_structure_4 = PConvBNActiv(512 + 256, 256, activ='leaky')
        self.dc_structure_3 = PConvBNActiv(256 + 128, 128, activ='leaky')
        self.dc_structure_2 = PConvBNActiv(128 + 64, 64, activ='leaky')
        self.dc_structure_1 = PConvBNActiv(64 + 2, 64, activ='leaky')
        self.dc_structure_1_out = PConvBNActiv(256, 64, activ='leaky')

        # -------------------
        # Projection Function
        # -------------------
        self.structure_feature_projection = Feature2Structure()
        self.texture_feature_projection = Feature2Texture()

        # -----------------------------------
        # Bi-directional Gated Feature Fusion
        # -----------------------------------
        self.bigff = BiGFF(in_channels=64, out_channels=64)

        # ------------------------------
        # Contextual Feature Aggregation
        # ------------------------------
        self.fusion_layer1 = nn.Sequential(
            nn.Conv2d(64 + 64, 64, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(negative_slope=0.2)
        )
        self.cfa = CFA(in_channels=64, out_channels=64)
        self.fusion_layer2 = nn.Sequential(
            nn.Conv2d(64 + 64, 64, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(negative_slope=0.2),
        )
        # self.out_layer = nn.Sequential(
        #     nn.Conv2d(64 + 64 + 64, 3, kernel_size=1),
        #     nn.Tanh()
        self.out_layer = nn.Sequential(
            nn.Conv2d(64+128 , 3, kernel_size=1),
            nn.Tanh()
        )

        if init_weights:
           self.apply(weights_init())

    def forward(self, input_image, input_edge, mask):

        ec_textures = {}
        ec_structures = {}

        input_image_32 = F.interpolate( input_image, scale_factor=0.125, mode='bilinear')
        mask_32 = F.interpolate(mask, scale_factor=0.125, mode='nearest')

        input_texture_mask = torch.cat((mask, mask, mask), dim=1)
        # input_texture_mask1=input_texture_mask.permute(2,3,1,0)
        out_T_1, input_texture_mask1 = self.netE(input_image_32, mask=mask_32, return_mask=True)
        out_T=self.transforme( out_T_1, input_texture_mask1, bool_mask=False)

        ec_textures['ec_t_0'], ec_textures['ec_t_masks_0'] = input_image, input_texture_mask
        ec_textures['ec_t_1'], ec_textures['ec_t_masks_1'] = self.ec_texture_1(ec_textures['ec_t_0'], ec_textures['ec_t_masks_0'])
        ec_textures['ec_t_2'], ec_textures['ec_t_masks_2'] = self.ec_texture_2(ec_textures['ec_t_1'], ec_textures['ec_t_masks_1'])
        ec_textures['ec_t_3'], ec_textures['ec_t_masks_3'] = self.ec_texture_3(ec_textures['ec_t_2'], ec_textures['ec_t_masks_2'])
        ec_textures['ec_t_4'], ec_textures['ec_t_masks_4'] = self.ec_texture_4(ec_textures['ec_t_3'], ec_textures['ec_t_masks_3'])
        ec_textures['ec_t_5'], ec_textures['ec_t_masks_5'] = self.ec_texture_5(ec_textures['ec_t_4'], ec_textures['ec_t_masks_4'])
        ec_textures['ec_t_6'], ec_textures['ec_t_masks_6'] = self.ec_texture_6(ec_textures['ec_t_5'], ec_textures['ec_t_masks_5'])
        ec_textures['ec_t_7'], ec_textures['ec_t_masks_7'] = self.ec_texture_7(ec_textures['ec_t_6'], ec_textures['ec_t_masks_6'])
        out_T = self.dc_structure_1_out(out_T,ec_textures['ec_t_masks_3'])

        input_structure_mask = torch.cat((mask, mask), dim=1)
        # ec_structures['ec_s_0'], ec_structures['ec_s_masks_0'] = input_edge, input_structure_mask
        # ec_structures['ec_s_1'], ec_structures['ec_s_masks_1'] = self.ec_structure_1(ec_structures['ec_s_0'], ec_structures['ec_s_masks_0'])
        # ec_structures['ec_s_2'], ec_structures['ec_s_masks_2'] = self.ec_structure_2(ec_structures['ec_s_1'], ec_structures['ec_s_masks_1'])
        # ec_structures['ec_s_3'], ec_structures['ec_s_masks_3'] = self.ec_structure_3(ec_structures['ec_s_2'], ec_structures['ec_s_masks_2'])
        # ec_structures['ec_s_4'], ec_structures['ec_s_masks_4'] = self.ec_structure_4(ec_structures['ec_s_3'], ec_structures['ec_s_masks_3'])
        # ec_structures['ec_s_5'], ec_structures['ec_s_masks_5'] = self.ec_structure_5(ec_structures['ec_s_4'], ec_structures['ec_s_masks_4'])
        # ec_structures['ec_s_6'], ec_structures['ec_s_masks_6'] = self.ec_structure_6(ec_structures['ec_s_5'], ec_structures['ec_s_masks_5'])
        # ec_structures['ec_s_7'], ec_structures['ec_s_masks_7'] = self.ec_structure_7(ec_structures['ec_s_6'], ec_structures['ec_s_masks_6'])
        # ec_structures['ec_s_7'] =self.transformer(ec_textures['ec_t_0'])
        # ec_structures['ec_s_masks_7'] =self.transformer( ec_textures['ec_t_masks_0'])
        # dc_texture, dc_tecture_mask = ec_structures['ec_s_7'], ec_structures['ec_s_masks_7']
        dc_texture, dc_tecture_mask = ec_textures['ec_t_7'], ec_textures['ec_t_masks_7']
        for _ in range(7, 0, -1):
            # if _==1:
            #
            #     ec_texture_skip = 'ec_t_{:d}'.format(_ - 1)
            #     ec_texture_masks_skip = 'ec_t_masks_{:d}'.format(_ - 1)
            #     dc_conv = 'dc_texture_{:d}'.format(_)
            #
            #     dc_texture = F.interpolate(dc_texture, scale_factor=2, mode='bilinear')
            #     out_T= F.interpolate(out_T, scale_factor=8, mode='bilinear')
            #     dc_tecture_mask = F.interpolate(dc_tecture_mask, scale_factor=2, mode='nearest')
            #
            #     dc_texture = torch.cat((dc_texture, ec_textures[ec_texture_skip],out_T), dim=1)
            #     dc_tecture_mask = torch.cat((dc_tecture_mask, ec_textures[ec_texture_masks_skip],out_T), dim=1)
            #
            #     dc_texture, dc_tecture_mask = getattr(self, dc_conv)(dc_texture, dc_tecture_mask)
            # else:
                ec_texture_skip = 'ec_t_{:d}'.format(_ - 1)
                ec_texture_masks_skip = 'ec_t_masks_{:d}'.format(_ - 1)
                dc_conv = 'dc_texture_{:d}'.format(_)

                dc_texture = F.interpolate(dc_texture, scale_factor=2, mode='bilinear')
                dc_tecture_mask = F.interpolate(dc_tecture_mask, scale_factor=2, mode='nearest')

                dc_texture = torch.cat((dc_texture, ec_textures[ec_texture_skip]), dim=1)
                dc_tecture_mask = torch.cat((dc_tecture_mask, ec_textures[ec_texture_masks_skip]), dim=1)

                dc_texture, dc_tecture_mask = getattr(self, dc_conv)(dc_texture, dc_tecture_mask)

        # dc_structure, dc_structure_masks = ec_textures['ec_t_7'], ec_textures['ec_t_masks_7']
        # for _ in range(7, 0, -1):
        #
        #     ec_structure_skip = 'ec_s_{:d}'.format(_ - 1)
        #     ec_structure_masks_skip = 'ec_s_masks_{:d}'.format(_ - 1)
        #     dc_conv = 'dc_structure_{:d}'.format(_)
        #
        #     dc_structure = F.interpolate(dc_structure, scale_factor=2, mode='bilinear')
        #     dc_structure_masks = F.interpolate(dc_structure_masks, scale_factor=2, mode='nearest')
        #
        #     dc_structure = torch.cat((dc_structure, ec_structures[ec_structure_skip]), dim=1)
        #     dc_structure_masks = torch.cat((dc_structure_masks, ec_structures[ec_structure_masks_skip]), dim=1)
        #
        #     dc_structure, dc_structure_masks = getattr(self, dc_conv)(dc_structure, dc_structure_masks)

        # -------------------
        # Projection Function
        # -------------------
        dc_structure=out_T[0]
        dc_structure= F.interpolate(dc_structure, scale_factor=8, mode='bilinear')
        projected_image = self.texture_feature_projection(dc_texture)
        projected_edge = self.structure_feature_projection(dc_structure)
        #
        output_bigff = self.bigff(dc_texture, dc_structure)

        output = self.fusion_layer1(output_bigff)
        output_atten = self.cfa(output, output)
        output = self.fusion_layer2(torch.cat((output, output_atten), dim=1))
        output = F.interpolate(output, scale_factor=2, mode='bilinear')
        output = self.out_layer(torch.cat((output, output_bigff), dim=1))
        # output = self.out_layer(output)

        # return output, projected_image, projected_edge
        return output,projected_image, projected_edge

    def train(self, mode=True):

        super().train(mode)

        if self.freeze_ec_bn:
            for name, module in self.named_modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
