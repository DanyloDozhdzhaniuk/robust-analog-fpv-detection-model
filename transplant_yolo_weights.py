import torch
from ultralytics import YOLO

def transplant_yolo_weights(base_model_path, output_model_path):
   
    model_80 = YOLO(base_model_path)
    state_dict_80 = model_80.model.state_dict()
    

    source_indices = torch.tensor([0, 2]) 
    
    arch_yaml = base_model_path.replace(".pt", ".yaml")

    model_2 = YOLO(arch_yaml)
    model_2.model = model_2.model.__class__(arch_yaml, nc=2)
    
    model_2.model.names = {0: 'person', 1: 'car'}
    
    state_dict_2 = model_2.model.state_dict()
    transplanted_state_dict = {}
    

    

    for key, param_80 in state_dict_80.items():
        if key in state_dict_2:
            param_2 = state_dict_2[key]
            
       
            if param_80.shape != param_2.shape:
             
                if len(param_80.shape) >= 1 and param_80.shape[0] == 80 and param_2.shape[0] == 2:
              
        
                    sliced_param = param_80[source_indices]
                    transplanted_state_dict[key] = sliced_param
                else:
               
                 
                    transplanted_state_dict[key] = param_2 
            else:
           
                transplanted_state_dict[key] = param_80



    model_2.model.load_state_dict(transplanted_state_dict)
    

    model_2.save(output_model_path)
